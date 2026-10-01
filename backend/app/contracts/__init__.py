"""抽取输出契约：加载 draft.schema.json 并校验 Extractor 输出。

契约文件同时是真实 LLM 接入方（Ollama structured output）的实现规范，
代码经此模块引用，文档见 README 与 schema 文件内的中文 description。
"""

from __future__ import annotations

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


def validate_draft_payload(payload: object) -> None:
    """校验初稿序列化形态（Draft.to_payload() 的输出）符合契约，不符则抛错。"""
    errors = sorted(jsonschema.Draft202012Validator(load_draft_schema()).iter_errors(payload), key=lambda e: list(e.path))
    if errors:
        details = "；".join(f"{list(err.path) or ['<root>']}: {err.message}" for err in errors[:5])
        raise DraftContractError(f"初稿输出不符合契约：{details}")
