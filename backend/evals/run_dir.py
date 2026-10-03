"""跑批产物（Run Artifacts）的读侧与派生视图：读懂一次跑批只学这一个 interface（票 #33 / spec #31）。

四个读方——第一口径评分（evals.score）、语义评分（evals.score_semantic）、
核验门（evals.verify_gate）、跑批报告渲染（evals.run.render_report）——全部经
本模块读取跑批产物：RunDir.open 打开既有目录（run.json 运行清单），iter_products
按清单顺序迭代逐样本产物；核验门对跑批编排器（evals.run）的回读 import 就此消失
——产物形状知识与派生视图的唯一源移到本模块。

落盘格式冻结（spec #31）：不改键、不加键、不迁移历史跑批目录——本模块只读不写。
逐样本 JSON 的完整格式说明见 evals.run 模块 docstring；PRODUCT_KEYS 为恒定键集
（18 键 + --fewshot 臂运行追加的 fewshot 键）的单一来源，与 run_sample 实际
落盘键集的相等性由 backend/tests/test_eval_run_dir.py 锚定。

派生视图只产出不改写产物（核验门的降 null 是它自己对视图的消费）：

- check_contract(draft, segments) —— 契约校验明细（schema / 锚点真实性 / null 语义）
- build_fabrication_check(draft, segments) —— 编造核查清单（非空字段与锚点分段原文并排）
- anchor_stats_view(draft, segments) —— 锚点统计基础三键（分段数 / 非空 / 空字段数）

写侧（新建 run 目录、清单条目与产物落盘的唯一入口）是票 #35，不在本模块。
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from app.contracts import draft_field_labels, draft_validation_errors
from app.extraction import DRAFT_FIELD_KEYS

#: 运行清单文件名：跑批产物的枚举入口（run_sample 落盘的逐样本 JSON 按此枚举）。
MANIFEST_FILENAME = "run.json"

#: 字段中文名：契约 schema description 的派生视图（ADR-0008 唯一源，
#: 经 app.contracts.draft_field_labels 取，不手抄 pdf_export 的旧映射）。
#: 四个读方共用本单一来源（此前 run/score/score_semantic 各自定义同名常量）。
FIELD_LABELS = draft_field_labels()

#: 逐样本产物的恒定键集（形状知识单一来源）：与 evals.run.run_sample 实际落盘
#: 键集相等性由测试锚定，写侧改键/加键先红那里。--fewshot 臂运行的产物在此之外
#: 追加 fewshot 键。完整键语义见 evals.run 模块 docstring。
PRODUCT_KEYS = (
    "sample_id",
    "source_id",
    "disease",
    "run_id",
    "impl",
    "model",
    "base_url",
    "consultation_id",
    "status",
    "error",
    "durations_ms",
    "segments",
    "draft",
    "contract",
    "anchor_stats",
    "fabrication_check",
    "gold",
    "first_sample_walk",
)


def check_contract(draft_payload: dict, segments: list[dict]) -> dict:
    """契约校验明细：schema（draft.schema.json）/ 锚点真实性 / null 语义三项。

    派生视图：只产出不改写产物（draft 与 segments 原样返回新结构）。
    """
    schema_errors = draft_validation_errors(draft_payload)

    known_ids = {seg["id"] for seg in segments}
    anchor_errors: list[str] = []
    for key, value in draft_payload.items():
        if value is None:
            continue
        missing = [sid for sid in value["anchor_segment_ids"] if sid not in known_ids]
        if missing:
            anchor_errors.append(f"{key}: 锚点指向不存在的转写分段 {sorted(missing)}")

    null_errors: list[str] = []
    if set(draft_payload) != set(DRAFT_FIELD_KEYS):
        null_errors.append(
            f"字段键不完整（应恒为 8 键）：{sorted(set(DRAFT_FIELD_KEYS) ^ set(draft_payload))}"
        )
    else:
        for key, value in draft_payload.items():
            if value is not None and (not value.get("text") or not value.get("anchor_segment_ids")):
                null_errors.append(f"{key}: 非空字段必须带非空 text 与至少一个锚点")

    return {
        "schema": {"ok": not schema_errors, "errors": schema_errors},
        "anchors": {"ok": not anchor_errors, "errors": anchor_errors},
        "null_semantics": {"ok": not null_errors, "errors": null_errors},
        "valid": not (schema_errors or anchor_errors or null_errors),
    }


def build_fabrication_check(draft_payload: dict, segments: list[dict]) -> list[dict]:
    """编造核对清单：每个非空字段与其锚点分段原文并排（供人工判读，无自动判定）。"""
    by_id = {seg["id"]: seg for seg in segments}
    rows: list[dict] = []
    for key in DRAFT_FIELD_KEYS:
        value = draft_payload.get(key)
        if value is None:
            continue
        rows.append(
            {
                "field_key": key,
                "field_label": FIELD_LABELS[key],
                "text": value["text"],
                "anchor_segments": [
                    {
                        "segment_id": sid,
                        "speaker": by_id[sid]["speaker"],
                        "text": by_id[sid]["text"],
                    }
                    for sid in value["anchor_segment_ids"]
                    if sid in by_id
                ],
            }
        )
    return rows


def anchor_stats_view(draft_payload: dict, segments: list[dict]) -> dict:
    """锚点统计基础三键：转写分段数 / 非空字段数 / 空字段数（「对话未提及」）。

    抽取器的锚点剔除计数增量（OllamaExtractor）由写侧在视图之上并入，不进
    本视图（只产出不改写）。核验门降 null 后的重算也消费本视图。
    """
    return {
        "segment_count": len(segments),
        "nonempty_field_count": sum(1 for value in draft_payload.values() if value is not None),
        "null_field_count": sum(1 for value in draft_payload.values() if value is None),
    }


class RunDir:
    """跑批产物目录的读侧句柄：打开既有目录、按清单顺序迭代逐样本产物。

    只读不改（新建目录与产物落盘是写侧，票 #35）。manifest 在 open 时读入；
    逐样本产物在首次迭代时读入并缓存——同一实例内重复访问零重复 I/O
    （评分链路单次 I/O 的载体）。products 返回浅拷贝列表，产物 dict 为共享
    引用：读方不得就地改写（派生视图另行产出，不改写产物）。
    """

    def __init__(self, path: Path, manifest: dict) -> None:
        self.path = Path(path)
        self.manifest = manifest
        self._products: list[dict] | None = None

    @classmethod
    def open(cls, run_dir: Path) -> "RunDir":
        """打开既有 run 目录（读 run.json 清单）；清单缺失统一报错口径。"""
        run_dir = Path(run_dir)
        manifest_path = run_dir / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"run 目录缺少 run.json：{run_dir}"
                "（应指向 evals.run 产出的 <out>/<run_id> 目录）"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return cls(run_dir, manifest)

    def iter_products(self) -> Iterator[dict]:
        """按清单顺序迭代逐样本产物（清单 samples 逐条 result_file）。"""
        self._ensure_products()
        yield from self._products

    @property
    def products(self) -> list[dict]:
        """全部逐样本产物（清单顺序）；首次访问触发一次 I/O，此后缓存复用。"""
        self._ensure_products()
        return list(self._products)

    def read_product(self, sample_id: str) -> dict:
        """读单个样本产物（按清单登记的 sample_id 查找；未登记则报错）。"""
        self._ensure_products()
        for product in self._products:
            if product.get("sample_id") == sample_id:
                return product
        raise FileNotFoundError(f"清单中无样本 {sample_id}：{self.path}")

    def _ensure_products(self) -> None:
        if self._products is not None:
            return
        products: list[dict] = []
        for entry in self.manifest.get("samples", []):
            result_path = self.path / entry["result_file"]
            if not result_path.is_file():
                raise FileNotFoundError(f"样本产物缺失：{result_path}")
            products.append(json.loads(result_path.read_text(encoding="utf-8")))
        self._products = products
