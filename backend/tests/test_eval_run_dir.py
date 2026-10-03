"""RunDir 读侧与派生视图（evals.run_dir）测试：票 #33 / spec #31。

被测缝（跑批产物四读方——第一口径评分/语义评分/核验门/跑批报告渲染——共同的读缝）：
- RunDir.open —— 打开既有 run 目录；清单缺失统一报错口径（消息单一来源）
- iter_products / products / read_product —— 按清单顺序迭代、读逐样本产物、
  缺失产物报错；同一实例单次 I/O（重复访问零重复读盘）
- 派生视图 check_contract / build_fabrication_check / anchor_stats_view ——
  只产出不改写产物（输入 draft 与 segments 原样）
- PRODUCT_KEYS —— 逐样本产物键集的单一来源（与 run_sample 实际落盘键集
  相等性锚定：落盘格式冻结，写侧改键先红这里）
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

import pytest

from app.extraction import DRAFT_FIELD_KEYS
from evals.run_dir import (
    FIELD_LABELS,
    PRODUCT_KEYS,
    RunDir,
    anchor_stats_view,
    build_fabrication_check,
    check_contract,
)

SEGMENTS = [{"id": 1, "speaker": "患者", "start_ms": 0, "end_ms": 10, "text": "咳嗽三天"}]


# ---------- 通用小夹具：任意载荷的 run 目录（读缝自身的测试载具，非产物形状母版） ----------


def _write_run_dir(tmp_path: Path, payloads: list[dict], *, run_id: str = "run-rd") -> Path:
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True)
    entries = []
    for payload in payloads:
        name = f"{payload['sample_id']}.json"
        (run_dir / name).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        entries.append(
            {
                "sample_id": payload["sample_id"],
                "status": "draft_ready",
                "contract_valid": None,
                "result_file": name,
                "pdf_file": None,
            }
        )
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "created_at": "2026-10-03T12:00:00",
                "impl": "fake",
                "model": None,
                "base_url": None,
                "scripts_dir": "evals/data/scripts",
                "gold_dir": "evals/data/gold",
                "sample_count": len(payloads),
                "samples": entries,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return run_dir


def _run_fake_batch(tmp_path: Path) -> Path:
    """evals.run（fake 假件）跑一个单样本批 → run 目录（真实落盘形态）。"""
    from app.fake_extractor import FakeExtractor
    from evals.run import run_batch

    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir(parents=True)
    (scripts_dir / "imcs21-dev-0001.json").write_text(
        json.dumps(
            {
                "id": "imcs21-dev-0001",
                "source_id": "00000001",
                "disease": "小儿咳嗽",
                "segments": [
                    {"speaker": "医生", "text": "孩子哪里不舒服？"},
                    {"speaker": "患者", "text": "咳嗽三天了，晚上厉害，还有点发烧。"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    run_batch(
        scripts_dir=scripts_dir,
        gold_dir=None,
        out_root=tmp_path / "runs",
        extractor=FakeExtractor(),
        impl="fake",
        run_id="run-fake",
    )
    return tmp_path / "runs" / "run-fake"


# ---------- 切片 1：打开既有目录 / 按清单顺序迭代 / 读逐样本产物 ----------


def test_open_reads_manifest_and_iterates_in_manifest_order(tmp_path):
    run_dir = _write_run_dir(
        tmp_path, [{"sample_id": "r2", "disease": "b"}, {"sample_id": "r1", "disease": "a"}]
    )
    rundir = RunDir.open(run_dir)

    assert rundir.path == run_dir
    assert rundir.manifest["run_id"] == "run-rd"
    assert rundir.manifest["sample_count"] == 2
    # 按清单顺序（非文件名排序）：r2 在清单前，迭代在前
    assert [p["sample_id"] for p in rundir.iter_products()] == ["r2", "r1"]
    assert [p["sample_id"] for p in rundir.products] == ["r2", "r1"]


def test_open_missing_manifest_raises_unified_error(tmp_path):
    """清单缺失统一报错口径：目录存在但无 run.json、目录不存在，同一消息。"""
    empty = tmp_path / "not-a-run"
    empty.mkdir()
    for path in (empty, tmp_path / "never-exists"):
        with pytest.raises(FileNotFoundError) as excinfo:
            RunDir.open(path)
        assert str(excinfo.value) == (
            f"run 目录缺少 run.json：{path}（应指向 evals.run 产出的 <out>/<run_id> 目录）"
        )


def test_iter_products_missing_result_file_raises(tmp_path):
    run_dir = _write_run_dir(
        tmp_path, [{"sample_id": "r1"}, {"sample_id": "r2"}]
    )
    (run_dir / "r2.json").unlink()
    with pytest.raises(FileNotFoundError, match=r"样本产物缺失.*r2\.json"):
        list(RunDir.open(run_dir).iter_products())


def test_read_product_by_sample_id_and_unknown_sample(tmp_path):
    rundir = RunDir.open(
        _write_run_dir(tmp_path, [{"sample_id": "r1", "disease": "a"}, {"sample_id": "r2"}])
    )
    assert rundir.read_product("r2")["sample_id"] == "r2"
    with pytest.raises(FileNotFoundError, match="清单中无样本"):
        rundir.read_product("nope")


def test_products_read_once_across_repeated_access(tmp_path, monkeypatch):
    """单次 I/O：同一 RunDir 实例重复迭代/取列表/单读，产物文件各读盘一次。"""
    counts: Counter = Counter()
    original = Path.read_text

    def counting_read(self, *args, **kwargs):
        counts[self.name] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read)
    rundir = RunDir.open(
        _write_run_dir(tmp_path, [{"sample_id": "r1"}, {"sample_id": "r2"}])
    )
    list(rundir.iter_products())
    list(rundir.iter_products())
    rundir.products
    rundir.read_product("r1")
    assert counts["run.json"] == 1
    assert counts["r1.json"] == 1 and counts["r2.json"] == 1


# ---------- 切片 2：既有跑批目录原样可读（落盘格式冻结，零迁移） ----------


def test_run_batch_products_openable_via_run_dir(tmp_path):
    rundir = RunDir.open(_run_fake_batch(tmp_path))
    assert rundir.manifest["run_id"] == "run-fake"
    products = list(rundir.iter_products())
    assert [p["sample_id"] for p in products] == ["imcs21-dev-0001"]
    assert products[0]["status"] == "draft_ready"


def test_product_keys_equal_real_run_sample_output_keys(tmp_path):
    """PRODUCT_KEYS 键集单一来源：与 run_sample 实际落盘键集相等（假件非臂
    跑批无 fewshot 键）；写侧改键/加键先红这里。"""
    products = list(RunDir.open(_run_fake_batch(tmp_path)).iter_products())
    assert set(products[0]) == set(PRODUCT_KEYS)
    assert "fewshot" not in PRODUCT_KEYS  # 臂运行追加键不在恒定键集


# ---------- 切片 3：派生视图（契约校验 / 编造核查 / 锚点统计） ----------


def _draft_with(chief: str | None = "咳嗽3天") -> dict:
    draft = {key: None for key in DRAFT_FIELD_KEYS}
    if chief is not None:
        draft["chief_complaint"] = {"text": chief, "anchor_segment_ids": [1]}
    return draft


def test_derived_views_produce_without_mutating_inputs():
    """派生视图只产出不改写产物：三种视图调用后输入 draft/segments 逐字节原样。"""
    draft, segments = _draft_with(), copy.deepcopy(SEGMENTS)
    snapshot = copy.deepcopy(draft)

    contract = check_contract(draft, segments)
    fabrication = build_fabrication_check(draft, segments)
    stats = anchor_stats_view(draft, segments)

    assert draft == snapshot
    assert contract["valid"] is True
    assert contract["schema"]["ok"] and contract["anchors"]["ok"]
    assert contract["null_semantics"]["ok"]
    assert [row["field_key"] for row in fabrication] == ["chief_complaint"]
    assert fabrication[0]["field_label"] == FIELD_LABELS["chief_complaint"] == "主诉"
    assert fabrication[0]["anchor_segments"][0]["text"] == "咳嗽三天"
    assert stats == {"segment_count": 1, "nonempty_field_count": 1, "null_field_count": 7}


def test_check_contract_flags_unknown_anchor_and_key_loss():
    draft = {key: None for key in DRAFT_FIELD_KEYS}
    draft["chief_complaint"] = {"text": "咳嗽3天", "anchor_segment_ids": [99]}
    contract = check_contract(draft, SEGMENTS)
    assert contract["anchors"]["ok"] is False
    assert any("不存在的转写分段" in err for err in contract["anchors"]["errors"])

    broken = dict(draft)
    broken.pop("diagnosis")  # 键不完整 → null 语义错误
    broken["chief_complaint"] = {"text": "咳嗽3天", "anchor_segment_ids": [1]}
    assert check_contract(broken, SEGMENTS)["null_semantics"]["ok"] is False


def test_anchor_stats_view_counts_all_null_and_full_drafts():
    assert anchor_stats_view(_draft_with(None), []) == {
        "segment_count": 0, "nonempty_field_count": 0, "null_field_count": 8,
    }
    assert anchor_stats_view(_draft_with(), SEGMENTS)["nonempty_field_count"] == 1
