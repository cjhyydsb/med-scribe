"""RunDir 读侧与派生视图（evals.run_dir）测试：票 #33 / spec #31。

被测缝（跑批产物四读方——第一口径评分/第二口径评分/核验门/跑批报告渲染——共同的读缝）：
- RunDir.open —— 打开既有 run 目录；清单缺失统一报错口径（消息单一来源）
- iter_products / products / read_product —— 按清单顺序迭代、读逐样本产物、
  缺失产物报错；同一实例单次 I/O（重复访问零重复读盘）
- 派生视图 check_contract / build_fabrication_check / anchor_stats_view ——
  只产出不改写产物（输入 draft 与 segments 原样）
- PRODUCT_KEYS —— 逐样本产物键集的单一来源（与 run_sample 实际落盘键集
  相等性锚定：落盘格式冻结，写侧改键先红这里）
- 写侧（票 #35）—— RunDir.create 新建目录与清单骨架 / new_product 产物
  骨架（键序=PRODUCT_KEYS）/ manifest_entry 清单条目 / write_product +
  write_manifest 落盘；写侧产物经 RunDir.open 原样可读回（读写同一缝）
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
    # 锚点错误明细逐字钉死（落盘格式冻结，#38 统一有效性循环前后不变）
    assert contract["anchors"]["errors"] == [
        "chief_complaint: 锚点指向不存在的转写分段 [99]"
    ]

    broken = dict(draft)
    broken.pop("diagnosis")  # 键不完整 → null 语义错误
    broken["chief_complaint"] = {"text": "咳嗽3天", "anchor_segment_ids": [1]}
    assert check_contract(broken, SEGMENTS)["null_semantics"]["ok"] is False


def test_check_contract_anchor_errors_per_field_in_payload_order():
    """锚点错误明细口径钉死（#38 统一前先钉）：逐字段一条、字段原序、
    编号排序；同字段多缺失编号的排序结果与历史口径逐字节一致。"""
    draft = {key: None for key in DRAFT_FIELD_KEYS}
    draft["chief_complaint"] = {"text": "咳嗽3天", "anchor_segment_ids": [99, 1, 98]}
    draft["diagnosis"] = {"text": "上感", "anchor_segment_ids": [97]}
    contract = check_contract(draft, SEGMENTS)
    assert contract["anchors"]["errors"] == [
        "chief_complaint: 锚点指向不存在的转写分段 [98, 99]",
        "diagnosis: 锚点指向不存在的转写分段 [97]",
    ]


def test_anchor_stats_view_counts_all_null_and_full_drafts():
    assert anchor_stats_view(_draft_with(None), []) == {
        "segment_count": 0, "nonempty_field_count": 0, "null_field_count": 8,
    }
    assert anchor_stats_view(_draft_with(), SEGMENTS)["nonempty_field_count"] == 1


# ---------- 切片 4：四读方过同一缝（读侧收敛的可见行为） ----------


def test_missing_manifest_error_shared_by_score_semantic_and_gate(tmp_path):
    """统一报错口径：第一口径评分 / 第二口径评分 / 核验门对清单缺失报同一消息
    （RunDir.open 单源；此前 verify_gate 自带第二套文案）。"""
    from evals.score import score_run
    from evals.score_semantic import score_run_semantic
    from evals.verify_gate import FieldVerifier, gate_run

    empty = tmp_path / "no-run"
    empty.mkdir()
    expected = (
        f"run 目录缺少 run.json：{empty}（应指向 evals.run 产出的 <out>/<run_id> 目录）"
    )
    with pytest.raises(FileNotFoundError) as score_exc:
        score_run(empty)
    with pytest.raises(FileNotFoundError) as semantic_exc:
        score_run_semantic(empty, judge=None)
    verifier = FieldVerifier(
        model="m", base_url="http://ollama.test:11434", transport=lambda **kwargs: None
    )
    with pytest.raises(FileNotFoundError) as gate_exc:
        gate_run(empty, verifier=verifier)
    assert str(score_exc.value) == expected
    assert str(semantic_exc.value) == expected
    assert str(gate_exc.value) == expected


def test_score_run_semantic_reads_products_once(tmp_path, monkeypatch):
    """评分链路单次 I/O：第二口径评分每个产物文件只读盘一遍（此前 v1 确定层一遍 +
    判定条目派生再全量读一遍）。"""
    from eval_run_fixture import build_run_dir, make_product
    from evals.score_semantic import score_run_semantic

    draft = {key: None for key in DRAFT_FIELD_KEYS}
    draft["chief_complaint"] = {"text": "咳嗽3天", "anchor_segment_ids": [1]}
    product = make_product(
        "s1",
        draft=draft,
        gold_report={"主诉": "咳嗽3天", "现病史": None, "既往史": None,
                     "辅助检查": None, "诊断": None, "建议": None},
    )
    run_dir = build_run_dir(tmp_path, [product])

    counts: Counter = Counter()
    original = Path.read_text

    def counting_read(self, *args, **kwargs):
        counts[self.name] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read)
    payload = score_run_semantic(run_dir, judge=None)
    assert payload["samples"][0]["scored"] is True  # 前置：载荷正常产出
    assert counts["run.json"] == 1
    assert counts["s1.json"] == 1


def test_render_report_reads_through_run_dir(tmp_path):
    """跑批报告渲染读方过同一缝：经 RunDir 打开既有目录渲染 == 内存清单/产物
    渲染（逐字节一致；跑批进行中的写侧调用仍传内存数据，写侧收敛是 #35）。"""
    from evals.run import render_report

    rundir = RunDir.open(_run_fake_batch(tmp_path))
    assert render_report(rundir) == render_report(rundir.manifest, rundir.products)


# ---------- 切片 5：写侧（票 #35）——新建目录 / 清单条目与逐样本产物落盘的唯一入口 ----------


def test_create_builds_run_dir_with_frozen_manifest_skeleton(tmp_path):
    """RunDir.create 新建 <out_root>/<run_id> 目录并组装清单骨架：键序冻结
    （run_id/created_at/impl/model/base_url/scripts_dir/gold_dir/sample_count/samples）。"""
    from evals.run_dir import RunMeta

    meta = RunMeta(
        run_id="run-new", impl="ollama", model="qwen3.6:35b-a3b",
        base_url="http://127.0.0.1:11434",
    )
    rundir = RunDir.create(
        tmp_path,
        meta,
        scripts_dir=tmp_path / "scripts",
        gold_dir=tmp_path / "gold",
        sample_count=3,
        created_at="2026-10-03T12:00:00+08:00",
    )
    assert rundir.path == tmp_path / "run-new"
    assert rundir.path.is_dir()
    assert list(rundir.manifest) == [
        "run_id", "created_at", "impl", "model", "base_url",
        "scripts_dir", "gold_dir", "sample_count", "samples",
    ]
    assert rundir.manifest["scripts_dir"] == str(tmp_path / "scripts")
    assert rundir.manifest["gold_dir"] == str(tmp_path / "gold")
    assert rundir.manifest["samples"] == []


def test_create_defaults_and_fewshot_arm_key(tmp_path):
    """缺省 created_at 为本地时区秒精度 ISO；gold_dir 缺省 None；臂运行的
    fewshot 配置（describe() 的样例库/k/条数）追加在清单尾部。"""
    import re

    from evals.run_dir import RunMeta

    meta = RunMeta(run_id="run-arm", impl="ollama", model="m", base_url="u")
    rundir = RunDir.create(
        tmp_path, meta, scripts_dir="evals/data/scripts", sample_count=1,
        fewshot={"k": 3, "example_count": 5},
    )
    assert rundir.manifest["gold_dir"] is None
    assert rundir.manifest["fewshot"] == {"k": 3, "example_count": 5}
    assert list(rundir.manifest)[-1] == "fewshot"
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}",
        rundir.manifest["created_at"],
    )


def test_new_product_shape_frozen_to_product_keys():
    """产物骨架 18 键且顺序恰为 PRODUCT_KEYS（键序=落盘字节形态）；臂运行
    追加 fewshot=null，非臂运行无该键。"""
    from evals.run_dir import RunMeta, new_product

    meta = RunMeta(run_id="run-new", impl="fake", model=None, base_url=None)
    product = new_product(
        meta, sample_id="s1", source_id="00000001", disease="小儿咳嗽",
        gold={"id": "s1"},
    )
    assert tuple(product) == PRODUCT_KEYS
    assert product["sample_id"] == "s1"
    assert product["run_id"] == "run-new" and product["impl"] == "fake"
    assert product["status"] is None and product["error"] is None
    assert product["durations_ms"] == {} and product["segments"] == []
    assert product["draft"] is None and product["contract"] is None
    assert product["gold"] == {"id": "s1"} and product["first_sample_walk"] is None
    assert "fewshot" not in product  # 非臂运行产物形态与 baseline 完全一致

    arm = new_product(meta, sample_id="s1", source_id=None, disease=None,
                      gold=None, arm=True)
    assert tuple(arm) == PRODUCT_KEYS + ("fewshot",)
    assert arm["fewshot"] is None  # 臂运行恒有该键；抽取未发生保持 null


def test_manifest_entry_derives_five_frozen_keys():
    """清单样本条目 5 键派生：contract 有无、首样本走查 PDF 有无。"""
    from evals.run_dir import manifest_entry

    ok = {"sample_id": "s1", "status": "draft_ready", "contract": {"valid": True},
          "first_sample_walk": {"pdf_file": "s1.pdf"}}
    assert manifest_entry(ok) == {
        "sample_id": "s1", "status": "draft_ready", "contract_valid": True,
        "result_file": "s1.json", "pdf_file": "s1.pdf",
    }
    failed = {"sample_id": "s2", "status": "failed", "contract": None,
              "first_sample_walk": None}
    assert manifest_entry(failed) == {
        "sample_id": "s2", "status": "failed", "contract_valid": None,
        "result_file": "s2.json", "pdf_file": None,
    }
    walk_failed = {"sample_id": "s3", "status": "draft_ready",
                   "contract": {"valid": False},
                   "first_sample_walk": {"error": "首样本编辑定稿导出失败：boom"}}
    assert manifest_entry(walk_failed)["pdf_file"] is None  # 走查失败无 PDF 不登记


def test_write_product_flushes_and_registers_readable_by_open(tmp_path):
    """write_product：产物按 dump_json 规范落盘 + 清单条目登记；write_manifest
    落 run.json 后读侧 RunDir.open 原样可消费（写侧产物=读侧输入，同一缝）。"""
    from evals.run_dir import RunMeta, new_product

    meta = RunMeta(run_id="run-write", impl="fake", model=None, base_url=None)
    rundir = RunDir.create(
        tmp_path, meta, scripts_dir=tmp_path / "scripts", sample_count=2,
        created_at="2026-10-03T12:00:00+08:00",
    )
    products = []
    for sample_id in ("s1", "s2"):
        product = new_product(meta, sample_id=sample_id, source_id=None,
                              disease=None, gold=None)
        product["status"] = "draft_ready"
        product["contract"] = {"valid": sample_id == "s1"}
        products.append(product)
        rundir.write_product(product)

    for product in products:
        raw = (rundir.path / f"{product['sample_id']}.json").read_text(encoding="utf-8")
        assert raw == json.dumps(product, ensure_ascii=False, indent=2) + "\n"
    assert [e["sample_id"] for e in rundir.manifest["samples"]] == ["s1", "s2"]
    assert rundir.manifest["samples"][0]["contract_valid"] is True
    assert rundir.manifest["samples"][1]["contract_valid"] is False

    rundir.write_manifest()
    reopened = RunDir.open(rundir.path)
    assert reopened.manifest == rundir.manifest
    assert reopened.products == products

