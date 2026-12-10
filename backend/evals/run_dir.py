"""跑批产物（Run Artifacts）的读侧、派生视图与写侧：产物形状的读与写权威唯一（票 #33 / #35 / spec #31）。

四个读方——第一口径评分（evals.score）、第二口径评分（evals.score_semantic）、
核验门（evals.verify_gate）、跑批报告渲染（evals.run.render_report）——全部经
本模块读取跑批产物：RunDir.open 打开既有目录（run.json 运行清单），iter_products
按清单顺序迭代逐样本产物；核验门对跑批编排器（evals.run）的回读 import 就此消失
——产物形状知识与派生视图的唯一源移到本模块。

写方（跑批编排器 evals.run.run_batch）同样只经本模块落盘（票 #35）：新建目录、
清单条目与逐样本产物的构造知识不再内联在编排器——

- RunMeta —— 一次跑批的标识与抽取配置（写入 run.json 与逐样本产物）
- RunDir.create(out_root, meta, ...) —— 新建 <out_root>/<run_id> 目录并组装清单骨架
- new_product(meta, ...) —— 逐样本产物骨架（18 键序恒为 PRODUCT_KEYS）
- manifest_entry(product) —— 清单样本条目（5 键，由产物派生）
- RunDir.write_product(product) —— 产物落盘 + 清单条目登记
- RunDir.write_manifest() —— 清单落盘 run.json

落盘格式冻结（spec #31）：不改键、不加键、不迁移历史跑批目录——同一输入的
跑批在写侧收敛前后逐字节一致（backend/tests/test_eval_run.py 冻结母版回归钉
锚定）。逐样本 JSON 的完整格式说明见 evals.run 模块 docstring；PRODUCT_KEYS
为恒定键集（18 键 + --fewshot 臂运行追加的 fewshot 键）的单一来源，与实际
落盘键集的相等性由 backend/tests/test_eval_run_dir.py 锚定。

派生视图只产出不改写产物（核验门的降 null 是它自己对视图的消费）：

- check_contract(draft, segments) —— 契约校验明细（schema / 锚点真实性 / null 语义；
  锚点有效性循环与产品初稿核验同一来源 app.extraction.missing_anchor_ids，票 #38）
- build_fabrication_check(draft, segments) —— 编造核查清单（非空字段与锚点分段原文并排）
- anchor_stats_view(draft, segments) —— 锚点统计基础三键（分段数 / 非空 / 空字段数）
"""

from __future__ import annotations

import json
import re
import shutil
from contextlib import contextmanager
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from app.contracts import draft_field_labels, draft_validation_errors
from app.extraction import DRAFT_FIELD_KEYS, missing_anchor_ids
from evals.output import dump_json

#: 运行清单文件名：跑批产物的枚举入口（run_sample 落盘的逐样本 JSON 按此枚举）。
MANIFEST_FILENAME = "run.json"

#: 字段中文名：契约 schema description 的派生视图（ADR-0008 唯一源，
#: 经 app.contracts.draft_field_labels 取，不手抄 pdf_export 的旧映射）。
#: 四个读方共用本单一来源（此前 run/score/score_semantic 各自定义同名常量）。
FIELD_LABELS = draft_field_labels()

#: 逐样本产物的恒定键集（形状知识单一来源）：new_product 产物骨架的键序恒为
#: 本元组，与实际落盘键集的相等性由测试锚定，改键/加键先红那里。--fewshot
#: 臂运行的产物在此之外追加 fewshot 键。完整键语义见 evals.run 模块 docstring。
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


@dataclass(frozen=True)
class RunMeta:
    """一次跑批的标识与抽取配置（写入 run.json 与逐样本产物）。

    自 evals.run 移入（票 #35：清单骨架与产物骨架同源消费；evals.run 重导出，
    历史 import 路径 ``from evals.run import RunMeta`` 继续可用）。
    """

    run_id: str
    impl: str  # fake | ollama
    model: str | None
    base_url: str | None


def new_product(
    meta: RunMeta,
    *,
    sample_id: str,
    source_id: str | None,
    disease: str | None,
    gold: dict | None,
    arm: bool = False,
) -> dict:
    """逐样本产物的初始骨架（键序恒为 PRODUCT_KEYS；臂运行追加 fewshot=null）。

    跑批编排器不再内联构造产物 dict（票 #35）：骨架出自本函数，后续按流程
    就地补 status/segments/draft 等值。臂运行（arm=True）恒有 fewshot 键，
    抽取未发生（上传失败等）保持 null。
    """
    product: dict = {
        "sample_id": sample_id,
        "source_id": source_id,
        "disease": disease,
        "run_id": meta.run_id,
        "impl": meta.impl,
        "model": meta.model,
        "base_url": meta.base_url,
        "consultation_id": None,
        "status": None,
        "error": None,
        "durations_ms": {},
        "segments": [],
        "draft": None,
        "contract": None,
        "anchor_stats": None,
        "fabrication_check": [],
        "gold": gold,
        "first_sample_walk": None,
    }
    assert tuple(product) == PRODUCT_KEYS  # 键集与键序冻结守卫（落盘字节形态）
    if arm:
        product["fewshot"] = None
    return product


def manifest_entry(product: dict) -> dict:
    """清单样本条目（5 键，由产物派生）：run.json 的 samples 列表逐条。

    跑批编排器不再内联构造清单条目（票 #35）：登记口径（contract 有无、
    首样本走查 PDF 有无）单一源在此。
    """
    return {
        "sample_id": product["sample_id"],
        "status": product["status"],
        "contract_valid": product["contract"]["valid"] if product["contract"] else None,
        "result_file": f"{product['sample_id']}.json",
        "pdf_file": (
            product["first_sample_walk"].get("pdf_file")
            if product["first_sample_walk"]
            else None
        ),
    }


def check_contract(draft_payload: dict, segments: list[dict]) -> dict:
    """契约校验明细：schema（draft.schema.json）/ 锚点真实性 / null 语义三项。

    派生视图：只产出不改写产物（draft 与 segments 原样返回新结构）。
    锚点真实性经产品侧同一来源（app.extraction.missing_anchor_ids，票 #38）；
    错误明细的消息措辞为落盘冻结口径，与产品红线抛错消息刻意不同形。
    """
    schema_errors = draft_validation_errors(draft_payload)

    missing_by_field = missing_anchor_ids(
        {
            key: value["anchor_segment_ids"] if value is not None else None
            for key, value in draft_payload.items()
        },
        {seg["id"] for seg in segments},
    )
    anchor_errors: list[str] = [
        f"{key}: 锚点指向不存在的转写分段 {sorted(missing)}"
        for key, missing in missing_by_field.items()
    ]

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
    """跑批产物目录的读写句柄：打开既有（open）/ 新建（create）同一缝。

    manifest 在 open 时读入（create 时在内存组装、write_manifest 落盘）；
    逐样本产物在首次迭代时读入并缓存——同一实例内重复访问零重复 I/O
    （评分链路单次 I/O 的载体）。products 返回浅拷贝列表，产物 dict 为共享
    引用：读方不得就地改写（派生视图另行产出，不改写产物）；写方经
    write_product 落盘（产物缓存随之失效，读侧按清单现状重读）。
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

    @classmethod
    def create(
        cls,
        out_root: Path,
        meta: RunMeta,
        *,
        scripts_dir: Path | str,
        gold_dir: Path | str | None = None,
        sample_count: int,
        fewshot: dict | None = None,
        created_at: str | None = None,
    ) -> "RunDir":
        """新建 run 目录（写侧唯一入口）：<out_root>/<run_id>/ + 清单骨架。

        骨架键序冻结（run_id/created_at/impl/model/base_url/scripts_dir/
        gold_dir/sample_count/samples[+fewshot]）；created_at 缺省为当前本地
        时区秒精度 ISO，测试夹具可显式传固定值。清单在 write_manifest 落盘，
        逐样本产物经 write_product——本方法只建目录不写文件。
        """
        run_dir = Path(out_root) / meta.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest: dict = {
            "run_id": meta.run_id,
            "created_at": created_at
            or datetime.now().astimezone().isoformat(timespec="seconds"),
            "impl": meta.impl,
            "model": meta.model,
            "base_url": meta.base_url,
            "scripts_dir": str(scripts_dir),
            "gold_dir": str(gold_dir) if gold_dir else None,
            "sample_count": sample_count,
            "samples": [],
        }
        if fewshot is not None:
            manifest["fewshot"] = fewshot  # 臂配置溯源：样例库/k/条数（describe()）
        return cls(run_dir, manifest)

    @contextmanager
    def stage_derived(self, target: Path, *, cache_filename: str) -> Iterator["RunDir"]:
        seen = {MANIFEST_FILENAME, cache_filename.casefold(), 'verify-gate.json', 'scores.json',
                'scores-v2.json', 'judge-v2-cache.json'}
        for product in self.iter_products():
            sample_id = product.get('sample_id')
            if not isinstance(sample_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,249}', sample_id):
                raise ValueError('sample_id 必须是可安全用作文件名的标识符')
            filename = f'{sample_id.casefold()}.json'
            if filename in seen or re.fullmatch(r'con|prn|aux|nul|(?:com|lpt)[1-9]', sample_id.casefold()):
                raise ValueError('sample_id 文件名重复或保留')
            seen.add(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent, prefix=".derived-") as temp:
            stage = Path(temp) / "run"
            stage.mkdir()
            cache = target / cache_filename
            staged_cache = stage / cache_filename
            if cache.is_file():
                shutil.copyfile(cache, staged_cache)
            derived = RunDir(stage, {**self.manifest, "run_id": target.name, "samples": []})
            yield derived
            derived.write_manifest()
            if not target.exists():
                stage.rename(target)
                return
            for file in stage.iterdir():
                if file == staged_cache:
                    continue
                prior = target / file.name
                if not prior.is_file() or file.read_bytes() != prior.read_bytes():
                    raise FileExistsError(f"门控结果不同（{file.name}），请使用新目录：{target}")
            if not cache.is_file() or staged_cache.read_bytes() != cache.read_bytes():
                staged_cache.replace(cache)

    def write_product(self, product: dict, *, register_pdf: bool = True) -> None:
        """写逐样本产物并登记清单条目：<sample_id>.json 落盘 + samples 追加。

        产物与条目的构造知识分别在 new_product / manifest_entry（编排器只
        调本方法落盘）；产物缓存失效，读侧此后按清单现状重读。
        """
        entry = manifest_entry(product)
        if not register_pdf:
            entry["pdf_file"] = None
        dump_json(self.path / entry["result_file"], product)
        self.manifest.setdefault("samples", []).append(entry)
        self._products = None

    def write_manifest(self) -> None:
        """清单落盘 run.json（dump_json 确定性形态；重复调用幂等）。"""
        dump_json(self.path / MANIFEST_FILENAME, self.manifest)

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
