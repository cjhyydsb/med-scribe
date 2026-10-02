"""抽取输出契约：加载 draft.schema.json 并校验 Extractor 输出。

契约文件同时是真实 LLM 接入方（Ollama structured output）的实现规范，
代码经此模块引用，文档见 README 与 schema 文件内的中文 description。
Ollama format 只消费契约的程序化内联展开视图（inline_schema_refs），
不存在第二份手抄 schema（ADR-0008：契约文件是唯一源）。
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path

import jsonschema

_SCHEMA_PATH = Path(__file__).parent / "draft.schema.json"


class DraftContractError(ValueError):
    """初稿输出不符合 JSON Schema 契约。"""


@lru_cache(maxsize=1)
def load_draft_schema() -> dict:
    with _SCHEMA_PATH.open(encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def draft_field_labels() -> dict[str, str]:
    """字段键 → 字段中文名（如 chief_complaint → 主诉）。

    唯一源是契约 schema 各字段 property 的 description（ADR-0008）；
    字段缺 description 视为契约漂移，直接抛错（fail fast），
    不静默回退到任何手抄映射。返回缓存共享，调用方不得原地修改。
    """
    labels: dict[str, str] = {}
    for key, prop in load_draft_schema().get("properties", {}).items():
        if not isinstance(prop, dict) or not prop.get("description"):
            raise DraftContractError(
                f"契约字段 {key} 缺少 description（字段中文名唯一源，ADR-0008）"
            )
        labels[key] = prop["description"]
    return labels


def inline_schema_refs(schema: dict) -> dict:
    """把本地 $defs/$ref 递归内联展开成 Ollama format 可用的朴素 schema。

    Ollama 的 structured output 未承诺支持 $ref/$defs 等高级关键字
    （docs/research/ollama-structured-output.md §2），传 format 前必须展开。
    $ref 处的兄弟键（如字段的中文 description）合并进展开结果（不覆盖目标）。
    纯函数：不改动传入的契约对象，返回深拷贝。
    """
    defs = schema.get("$defs", {})

    def walk(node: object) -> object:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                name = ref.split("/")[-1]
                if name not in defs:
                    raise DraftContractError(f"契约 $ref 指向未定义的 $defs 条目：{ref}")
                merged = {k: v for k, v in node.items() if k != "$ref"}
                resolved = copy.deepcopy(defs[name])
                for key, value in merged.items():
                    resolved.setdefault(key, value)
                return walk(resolved)
            return {k: walk(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node

    return walk(schema)


@lru_cache(maxsize=1)
def load_ollama_format_schema() -> dict:
    """契约的内联展开视图（缓存共享，调用方不得原地修改）。"""
    return inline_schema_refs(load_draft_schema())


def draft_validation_errors(payload: object) -> list[str]:
    """列出初稿载荷的全部契约违规（无违规返回空列表）。

    与 validate_draft_payload 同源（同一 schema、同一 validator），供评测
    harness 逐条落盘契约校验明细；每条以字段路径为前缀，如
    ``chief_complaint: '' should be non-empty``。
    """
    errors = sorted(
        jsonschema.Draft202012Validator(load_draft_schema()).iter_errors(payload),
        key=lambda e: list(e.path),
    )
    return [f"{list(err.path) or ['<root>']}: {err.message}" for err in errors]


def validate_draft_payload(payload: object) -> None:
    """校验初稿序列化形态（Draft.to_payload() 的输出）符合契约，不符则抛错。"""
    errors = draft_validation_errors(payload)
    if errors:
        details = "；".join(errors[:5])
        raise DraftContractError(f"初稿输出不符合契约：{details}")
