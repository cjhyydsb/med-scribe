"""评测 harness（evals.run）测试：mock 层驱动全流程，不打真服务器。

被测缝：
- evals.run —— 跑批 harness：TestClient + create_eval_app 走产品真实状态机，
  逐样本结构化落盘产物 JSON、首样本编辑定稿导出 PDF、报告骨架渲染
- 抽取实现经注入：假件（FakeExtractor）与 mock 传输层的 OllamaExtractor
- app.contracts.draft_validation_errors —— 契约校验明细（见 test_extractor_contract）
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import AppConfig
from app.extraction import DRAFT_FIELD_KEYS
from app.fake_extractor import FakeExtractor
from evals.eval_app import create_eval_app
from evals.run import RunMeta, TimingExtractor, run_sample

SCRIPT_SEGMENTS = [
    {"speaker": "医生", "text": "您好，孩子哪里不舒服？"},
    {"speaker": "患者", "text": "咳嗽三天了，晚上厉害，还有点发烧。"},
    {"speaker": "医生", "text": "有痰吗？我量一下体温，再听听肺部。"},
    {"speaker": "患者", "text": "白痰不多，精神还行。"},
]

GOLD_REPORT = {
    "主诉": "咳嗽3天",
    "现病史": "咳嗽三天，夜间加重，伴发热",
    "辅助检查": "暂无",
    "既往史": "无特殊",
    "诊断": "急性支气管炎",
    "建议": "对症治疗",
}


def write_script(scripts_dir: Path, name: str, segments=None) -> Path:
    scripts_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "id": name,
        "source_id": "00000001",
        "disease": "小儿咳嗽",
        "segments": segments if segments is not None else SCRIPT_SEGMENTS,
    }
    path = scripts_dir / f"{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def write_gold(gold_dir: Path, name: str, report=None) -> Path:
    gold_dir.mkdir(parents=True, exist_ok=True)
    payload = {"id": name, "source_id": "00000001", "disease": "小儿咳嗽",
               "report": report if report is not None else GOLD_REPORT}
    path = gold_dir / f"{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def make_client(tmp_path, scripts_dir, extractor) -> TestClient:
    config = AppConfig(db_path=tmp_path / "eval.db", audio_dir=tmp_path / "audio")
    return TestClient(create_eval_app(config, scripts_dir, extractor))


RUN_META = RunMeta(run_id="run-test", impl="fake", model=None, base_url=None)


# ---------- 切片 1：假件实现单样本全流程 → 结构化产物 JSON ----------


def test_run_sample_fake_impl_reaches_draft_ready_with_structured_product(tmp_path):
    """假件抽取走真实状态机到 draft_ready，产物 JSON 结构完整（T4 离线重算的输入）。"""
    scripts_dir = tmp_path / "scripts"
    script = write_script(scripts_dir, "imcs21-dev-0001")
    write_gold(tmp_path / "gold", "imcs21-dev-0001")
    extractor = TimingExtractor(FakeExtractor())

    with make_client(tmp_path, scripts_dir, extractor) as client:
        product = run_sample(
            client, script, run_meta=RUN_META, gold_dir=tmp_path / "gold", timing=extractor
        )

    # 元信息
    assert product["sample_id"] == "imcs21-dev-0001"
    assert product["source_id"] == "00000001"
    assert product["disease"] == "小儿咳嗽"
    assert product["run_id"] == "run-test"
    assert product["impl"] == "fake"
    assert product["status"] == "draft_ready"
    assert product["consultation_id"]

    # 初稿 8 字段恒在（FakeExtractor 规则：主诉/现病史/查体非空，其余 null）
    draft = product["draft"]
    assert set(draft) == set(DRAFT_FIELD_KEYS)
    assert draft["chief_complaint"] is not None
    assert draft["past_history"] is None

    # 契约校验明细：schema / 锚点 / null 语义三项全过
    contract = product["contract"]
    assert contract["schema"]["ok"] and contract["schema"]["errors"] == []
    assert contract["anchors"]["ok"] and contract["anchors"]["errors"] == []
    assert contract["null_semantics"]["ok"] and contract["null_semantics"]["errors"] == []
    assert contract["valid"] is True

    # 编造核对清单：只列非空字段，字段文本与锚点分段原文并排
    rows = product["fabrication_check"]
    assert [row["field_key"] for row in rows] == [
        "chief_complaint", "present_illness", "physical_examination"
    ]
    assert rows[0]["field_label"] == "主诉"
    assert rows[0]["text"] == draft["chief_complaint"]["text"]
    anchor = rows[0]["anchor_segments"][0]
    seg_ids = {seg["id"] for seg in product["segments"]}
    assert anchor["segment_id"] in seg_ids
    assert anchor["speaker"] == "患者"
    assert anchor["text"] == SCRIPT_SEGMENTS[1]["text"]

    # 转写分段全量落盘（T4 离线重算的依据）与 gold 副本
    assert len(product["segments"]) == len(SCRIPT_SEGMENTS)
    assert product["gold"]["report"] == GOLD_REPORT

    # 耗时（毫秒，非负）
    assert product["durations_ms"]["upload_to_draft_ready"] >= 0
    assert product["durations_ms"]["extractor_call"] >= 0


def test_run_sample_without_gold_records_null(tmp_path):
    """gold 缺失不阻断跑批：产物 gold 字段为 null。"""
    scripts_dir = tmp_path / "scripts"
    script = write_script(scripts_dir, "imcs21-dev-0002")

    with make_client(tmp_path, scripts_dir, FakeExtractor()) as client:
        product = run_sample(client, script, run_meta=RUN_META, gold_dir=tmp_path / "gold")

    assert product["status"] == "draft_ready"
    assert product["gold"] is None


def test_run_sample_records_failed_status_and_error_without_raising(tmp_path):
    """抽取器抛错 → 问诊落 failed：产物记录状态与错误消息，跑批不中断。"""

    class BrokenExtractor:
        def extract(self, segments):
            raise RuntimeError("模型服务不可用")

    scripts_dir = tmp_path / "scripts"
    script = write_script(scripts_dir, "imcs21-dev-0003")

    with make_client(tmp_path, scripts_dir, BrokenExtractor()) as client:
        product = run_sample(client, script, run_meta=RUN_META)

    assert product["status"] == "failed"
    assert "初稿生成失败" in product["error"]
    assert product["draft"] is None
    assert product["contract"] is None
    assert product["fabrication_check"] == []


def test_run_sample_resets_stale_timing_before_each_sample(tmp_path):
    """逐样本重置 TimingExtractor.last_call_ms：本样本未及抽取（转写即失败）时，
    不得把上一样本的抽取耗时旧值记到本样本头上。"""
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir(parents=True)
    bad_script = scripts_dir / "imcs21-dev-0004.json"
    bad_script.write_text(
        json.dumps(
            {
                "id": "imcs21-dev-0004",
                "source_id": "00000001",
                "disease": "小儿咳嗽",
                "segments": "不是列表",  # 剧本转写器将拒绝 → status=failed，抽取不被调用
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    extractor = TimingExtractor(FakeExtractor())
    extractor.last_call_ms = 999.0  # 模拟上一样本残留的耗时旧值

    with make_client(tmp_path, scripts_dir, extractor) as client:
        product = run_sample(client, bad_script, run_meta=RUN_META, timing=extractor)

    assert product["status"] == "failed"
    assert "extractor_call" not in product["durations_ms"]


# ---------- 首条样本：编辑 → 定稿 → 导出 PDF ----------


def test_walk_first_sample_fills_first_null_field_finalizes_and_exports_pdf(tmp_path):
    """首样本编辑工作副本（补填第一个「对话未提及」字段）→ 定稿 → PDF 落 run 目录。"""
    from evals.run import walk_first_sample

    scripts_dir = tmp_path / "scripts"
    write_script(scripts_dir, "imcs21-dev-0001")
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    with make_client(tmp_path, scripts_dir, FakeExtractor()) as client:
        product = run_sample(client, scripts_dir / "imcs21-dev-0001.json", run_meta=RUN_META)
        walk = walk_first_sample(client, product, run_dir)

    # 假件初稿非空字段为主诉/现病史/查体 → 第一个 null 字段是既往史，评测手填补上
    assert walk["edited_field_key"] == "past_history"
    assert walk["edited_text"]
    assert walk["finalized"] is True

    # 定稿差异只含被编辑字段：初稿 null → 定稿手填文本
    assert walk["diff"] == [
        {"field_key": "past_history", "draft_text": None, "final_text": walk["edited_text"]}
    ]

    # PDF 落盘且为合法 PDF
    pdf_path = run_dir / walk["pdf_file"]
    assert walk["pdf_file"] == "imcs21-dev-0001.pdf"
    assert pdf_path.read_bytes()[:5] == b"%PDF-"
    assert walk["pdf_size_bytes"] == pdf_path.stat().st_size


def test_walk_first_sample_falls_back_when_no_null_field(tmp_path):
    """八个字段全非空时回退：对第一个非空字段原文本重放（仍走 PUT → 定稿 → 导出）。"""
    from evals.run import walk_first_sample

    all_fields_segments = [
        {"speaker": "患者", "text": "咳嗽三天了，还有点发烧。"},
        {"speaker": "患者", "text": "咳嗽、白痰，在家量体温 37.8 度。"},
        {"speaker": "患者", "text": "既往体健，没有慢性病，也没做手术。"},
        {"speaker": "患者", "text": "青霉素过敏。"},
        {"speaker": "医生", "text": "我给你量个体温，听听肺部，咽部看一下。"},
        {"speaker": "医生", "text": "先查个血常规，拍个胸片。"},
        {"speaker": "医生", "text": "考虑急性上呼吸道感染。"},
        {"speaker": "医生", "text": "开点药，多喝水，三天后复诊。"},
    ]
    scripts_dir = tmp_path / "scripts"
    write_script(scripts_dir, "imcs21-dev-0002", segments=all_fields_segments)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    with make_client(tmp_path, scripts_dir, FakeExtractor()) as client:
        product = run_sample(client, scripts_dir / "imcs21-dev-0002.json", run_meta=RUN_META)
        walk = walk_first_sample(client, product, run_dir)

    assert product["draft"]["allergy_history"] is not None  # 前置：8 字段确实全非空
    assert walk["edited_field_key"] == "chief_complaint"
    assert walk["finalized"] is True
    assert walk["diff"] == []  # 原文本重放：无实质差异
    assert (run_dir / walk["pdf_file"]).read_bytes()[:5] == b"%PDF-"


# ---------- 报告骨架 markdown 渲染 ----------


def base_manifest(**overrides) -> dict:
    manifest = {
        "run_id": "run-test",
        "created_at": "2026-10-02T12:00:00",
        "impl": "fake",
        "model": None,
        "base_url": None,
        "scripts_dir": "evals/data/scripts",
        "gold_dir": "evals/data/gold",
        "sample_count": 0,
        "samples": [],
    }
    manifest.update(overrides)
    return manifest


def test_render_report_contains_all_skeleton_sections(tmp_path):
    """报告骨架：契约汇总表、编造核对清单（待医生复核列）、think/format 与
    35B/8B 占位、耗时统计齐全；单元格内竖线/换行已转义。"""
    from evals.run import render_report

    tricky_segments = [
        {"speaker": "医生", "text": "哪里不舒服？"},
        {"speaker": "患者", "text": "咳嗽三天了|晚上厉害\n还有点发烧。"},
    ]
    scripts_dir = tmp_path / "scripts"
    write_script(scripts_dir, "imcs21-dev-0001", segments=tricky_segments)
    write_script(scripts_dir, "imcs21-dev-0002")

    products = []
    with make_client(tmp_path, scripts_dir, FakeExtractor()) as client:
        for name in ("imcs21-dev-0001", "imcs21-dev-0002"):
            products.append(
                run_sample(client, scripts_dir / f"{name}.json", run_meta=RUN_META)
            )

    manifest = base_manifest(sample_count=len(products))
    report = render_report(manifest, products)

    # 骨架各节标题与占位齐全
    assert "# 评测报告（骨架）— run-test" in report
    assert "## 一、契约校验汇总" in report
    assert "## 二、编造核对清单" in report
    assert "think 模式结论" in report and "（待填" in report
    assert "35B / 8B 对照" in report
    assert "## 五、耗时统计" in report

    # 契约汇总表：两样本各一行，全过
    assert "| imcs21-dev-0001 | draft_ready | 通过 | 通过 | 通过 |" in report
    assert "| imcs21-dev-0002 | draft_ready | 通过 | 通过 | 通过 |" in report

    # 编造核对清单：非空字段行 + 待医生复核列
    assert "| imcs21-dev-0001 | 主诉 | 咳嗽1周，伴低热 |" in report
    assert "医生判定" in report and "（待复核）" in report
    # 锚点分段原文进依据列：竖线转义、换行折叠，带分段号与说话人
    assert "[2] 患者：咳嗽三天了\\|晚上厉害 还有点发烧。" in report
    assert "\n还有点发烧" not in report  # 单元格内不得出现裸换行


def test_render_report_marks_failed_sample_with_error(tmp_path):
    """失败样本：契约三列显示 —，结论列带中文错误消息。"""
    from evals.run import render_report

    scripts_dir = tmp_path / "scripts"
    script = write_script(scripts_dir, "imcs21-dev-0009")

    class BrokenExtractor:
        def extract(self, segments):
            raise RuntimeError("模型服务不可用")

    with make_client(tmp_path, scripts_dir, BrokenExtractor()) as client:
        product = run_sample(client, script, run_meta=RUN_META)

    report = render_report(base_manifest(sample_count=1), [product])

    assert "| imcs21-dev-0009 | failed | — | — | — |" in report
    assert "失败：初稿生成失败" in report


# ---------- 跑批 run_batch + 命令行入口（假件空跑自测） ----------


def test_run_batch_fake_impl_products_and_report(tmp_path):
    """假件跑批自测：全部剧本 → run 目录（逐样本 JSON、run.json、报告、首样本 PDF）。"""
    from evals.run import run_batch

    scripts_dir = tmp_path / "scripts"
    for name in ("imcs21-dev-0001", "imcs21-dev-0002", "imcs21-dev-0003"):
        write_script(scripts_dir, name)
    write_gold(tmp_path / "gold", "imcs21-dev-0001")
    out_root = tmp_path / "runs"

    manifest = run_batch(
        scripts_dir=scripts_dir,
        gold_dir=tmp_path / "gold",
        out_root=out_root,
        extractor=FakeExtractor(),
        impl="fake",
        run_id="run-smoke",
    )

    run_dir = out_root / "run-smoke"
    assert manifest["run_id"] == "run-smoke"
    assert manifest["impl"] == "fake"
    assert manifest["sample_count"] == 3

    # 逐样本产物 JSON 均落盘且可解析
    products = []
    for entry in manifest["samples"]:
        path = run_dir / entry["result_file"]
        assert path.is_file()
        products.append(json.loads(path.read_text(encoding="utf-8")))
        assert entry["sample_id"] == products[-1]["sample_id"]
        assert entry["status"] == "draft_ready"
        assert entry["contract_valid"] is True

    # 仅首条样本走编辑 → 定稿 → 导出，PDF 落 run 目录
    assert products[0]["first_sample_walk"]["pdf_file"] == "imcs21-dev-0001.pdf"
    assert (run_dir / "imcs21-dev-0001.pdf").read_bytes()[:5] == b"%PDF-"
    assert manifest["samples"][0]["pdf_file"] == "imcs21-dev-0001.pdf"
    assert all(p["first_sample_walk"] is None for p in products[1:])

    # run.json（T4 入口）与报告骨架
    run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run_json == manifest
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    for sample_id in ("imcs21-dev-0001", "imcs21-dev-0002", "imcs21-dev-0003"):
        assert sample_id in report
    assert "35B / 8B 对照" in report


def test_run_batch_missing_scripts_dir_raises_with_hint(tmp_path):
    from evals.run import run_batch

    with pytest.raises(FileNotFoundError, match="evals.sample"):
        run_batch(
            scripts_dir=tmp_path / "nope",
            gold_dir=None,
            out_root=tmp_path / "runs",
            extractor=FakeExtractor(),
            impl="fake",
        )


def test_default_run_id_format_includes_impl_and_model_tag():
    from datetime import datetime

    from evals.run import default_run_id

    now = datetime(2026, 10, 2, 15, 30, 0)
    assert default_run_id("fake", None, now=now) == "20261002-153000-fake"
    # 模型名中的非法路径字符替换为连字符
    assert (
        default_run_id("ollama", "qwen3.6:35b-a3b", now=now)
        == "20261002-153000-qwen3.6-35b-a3b"
    )


def test_build_extractor_selects_impl():
    from app.ollama_extractor import OllamaExtractor
    from evals.run import build_extractor

    assert isinstance(build_extractor("fake"), FakeExtractor)
    ollama = build_extractor("ollama", base_url="http://ollama.test:11434", model="qwen3:8b")
    assert isinstance(ollama, OllamaExtractor)
    assert ollama._model == "qwen3:8b"
    assert ollama._base_url == "http://ollama.test:11434"
    with pytest.raises(ValueError, match="fake / ollama"):
        build_extractor("gpt-9999")


def test_cli_fake_mode_smoke(tmp_path, capsys):
    """命令行假件空跑自测：python -m evals.run --impl fake 全链路可跑通。"""
    from evals.run import main

    scripts_dir = tmp_path / "scripts"
    write_script(scripts_dir, "imcs21-dev-0001")
    write_script(scripts_dir, "imcs21-dev-0002")
    out_root = tmp_path / "runs"

    main(
        [
            "--impl", "fake",
            "--scripts-dir", str(scripts_dir),
            "--gold-dir", str(tmp_path / "gold"),
            "--out", str(out_root),
            "--run-id", "cli-smoke",
        ]
    )

    run_dir = out_root / "cli-smoke"
    assert (run_dir / "report.md").is_file()
    assert (run_dir / "run.json").is_file()
    assert (run_dir / "imcs21-dev-0001.json").is_file()
    assert (run_dir / "imcs21-dev-0001.pdf").is_file()
    assert not (run_dir / "imcs21-dev-0002.pdf").exists()  # 仅首样本导出
    out = capsys.readouterr().out
    assert "跑批完成" in out and "cli-smoke" in out


def test_cli_missing_scripts_dir_exits_with_hint(tmp_path):
    from evals.run import main

    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "--impl", "fake",
                "--scripts-dir", str(tmp_path / "nope"),
                "--out", str(tmp_path / "runs"),
            ]
        )
    assert excinfo.value.code == 2


def test_cli_limit_runs_subset(tmp_path):
    from evals.run import main

    scripts_dir = tmp_path / "scripts"
    for name in ("imcs21-dev-0001", "imcs21-dev-0002", "imcs21-dev-0003"):
        write_script(scripts_dir, name)
    out_root = tmp_path / "runs"

    main(
        [
            "--impl", "fake",
            "--scripts-dir", str(scripts_dir),
            "--out", str(out_root),
            "--run-id", "limit-smoke",
            "--limit", "2",
        ]
    )

    run_dir = out_root / "limit-smoke"
    assert sorted(p.name for p in run_dir.glob("imcs21-dev-*.json")) == [
        "imcs21-dev-0001.json", "imcs21-dev-0002.json"
    ]


# ---------- 单样本：mock 传输层的 OllamaExtractor 走同一 harness ----------


class FakeResponse:
    def __init__(self, content):
        self.message = type("Message", (), {"content": content})()


class RecordingTransport:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return FakeResponse(self.content)


def model_payload(**overrides) -> dict:
    payload = {key: None for key in DRAFT_FIELD_KEYS}
    payload["chief_complaint"] = {"text": "咳嗽1周，伴低热", "anchor_segment_ids": [2, 99]}
    payload.update(overrides)
    return payload


def test_run_sample_with_mock_ollama_extractor_cleans_and_counts_anchors(tmp_path):
    """mock 传输层返回含编造锚点 99 的合法初稿：harness 记录剔除计数与耗时。"""
    from app.ollama_extractor import OllamaExtractor

    scripts_dir = tmp_path / "scripts"
    script = write_script(scripts_dir, "imcs21-dev-0001")
    extractor = TimingExtractor(
        OllamaExtractor(model="qwen3.6:35b-a3b", transport=RecordingTransport(
            json.dumps(model_payload(), ensure_ascii=False)
        ))
    )
    meta = RunMeta(run_id="run-ollama", impl="ollama", model="qwen3.6:35b-a3b",
                   base_url="http://ollama.test:11434")

    with make_client(tmp_path, scripts_dir, extractor) as client:
        product = run_sample(client, script, run_meta=meta, timing=extractor)

    assert product["status"] == "draft_ready"
    # 编造锚点 99 被剔除，仅保留真实分段 2；剔除计数进入产物（锚点信息）
    assert product["draft"]["chief_complaint"]["anchor_segment_ids"] == [2]
    assert product["anchor_stats"]["extractor_removed_anchor_id_count"] == 1
    assert product["anchor_stats"]["extractor_dropped_anchor_field_count"] == 0
    assert product["durations_ms"]["extractor_call"] >= 0



# ---------- #35 落盘格式冻结：写侧收敛后跑批产物与重构前母版逐字节一致（回归钉） ----------


def _normalize_run_artifact(payload):
    """归一动态叶子（时间戳/耗时/问诊ID/PDF字节数）后的深拷贝。

    其余键集、键序、嵌套与取值原样保留——归一只针对每次跑批必然不同的值；
    归一后的 dump_json 序列化与冻结母版逐字节对比（#35 纯收敛纪律：
    同一输入跑批，重构前后落盘字节一致）。
    """
    if isinstance(payload, dict):
        out = {}
        for key, value in payload.items():
            if key == "durations_ms" and isinstance(value, dict):
                out[key] = {k: "<ms>" for k in value}
            elif key == "consultation_id":
                out[key] = "<cid>"
            elif key == "pdf_size_bytes":
                out[key] = "<pdf-bytes>"
            elif key == "created_at" and isinstance(value, str):
                out[key] = "<ts>"
            else:
                out[key] = _normalize_run_artifact(value)
        return out
    if isinstance(payload, list):
        return [_normalize_run_artifact(item) for item in payload]
    return payload


def _canonical_json(payload: dict) -> str:
    """evals.output.dump_json 的序列化形态（守卫落盘字节本身的格式不变）。"""
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


# 冻结母版：重构前（#33 读侧收敛后、#35 写侧收敛前）同输入跑批的落盘归一文本
PIN_RUN_JSON = (
    """{
  "run_id": "run-pin",
  "created_at": "<ts>",
  "impl": "fake",
  "model": null,
  "base_url": null,
  "scripts_dir": "<tmp>/scripts",
  "gold_dir": "<tmp>/gold",
  "sample_count": 2,
  "samples": [
    {
      "sample_id": "imcs21-dev-0001",
      "status": "draft_ready",
      "contract_valid": true,
      "result_file": "imcs21-dev-0001.json",
      "pdf_file": "imcs21-dev-0001.pdf"
    },
    {
      "sample_id": "imcs21-dev-0002",
      "status": "failed",
      "contract_valid": null,
      "result_file": "imcs21-dev-0002.json",
      "pdf_file": null
    }
  ]
}
"""
)

PIN_PRODUCT_DRAFT_READY = (
    """{
  "sample_id": "imcs21-dev-0001",
  "source_id": "00000001",
  "disease": "小儿咳嗽",
  "run_id": "run-pin",
  "impl": "fake",
  "model": null,
  "base_url": null,
  "consultation_id": "<cid>",
  "status": "draft_ready",
  "error": null,
  "durations_ms": {
    "upload_to_draft_ready": "<ms>",
    "extractor_call": "<ms>"
  },
  "segments": [
    {
      "id": 1,
      "speaker": "医生",
      "start_ms": 0,
      "end_ms": 1100,
      "text": "您好，孩子哪里不舒服？"
    },
    {
      "id": 2,
      "speaker": "患者",
      "start_ms": 1100,
      "end_ms": 2800,
      "text": "咳嗽三天了，晚上厉害，还有点发烧。"
    },
    {
      "id": 3,
      "speaker": "医生",
      "start_ms": 2800,
      "end_ms": 4500,
      "text": "有痰吗？我量一下体温，再听听肺部。"
    },
    {
      "id": 4,
      "speaker": "患者",
      "start_ms": 4500,
      "end_ms": 5500,
      "text": "白痰不多，精神还行。"
    }
  ],
  "draft": {
    "chief_complaint": {
      "text": "咳嗽1周，伴低热",
      "anchor_segment_ids": [
        2
      ]
    },
    "present_illness": {
      "text": "咳嗽1周，夜间为重，少量白痰，伴低热",
      "anchor_segment_ids": [
        2,
        4
      ]
    },
    "past_history": null,
    "allergy_history": null,
    "physical_examination": {
      "text": "体温37.8℃，双肺听诊未闻及明显干湿啰音",
      "anchor_segment_ids": [
        3
      ]
    },
    "auxiliary_examination": null,
    "diagnosis": null,
    "treatment_plan": null
  },
  "contract": {
    "schema": {
      "ok": true,
      "errors": []
    },
    "anchors": {
      "ok": true,
      "errors": []
    },
    "null_semantics": {
      "ok": true,
      "errors": []
    },
    "valid": true
  },
  "anchor_stats": {
    "segment_count": 4,
    "nonempty_field_count": 3,
    "null_field_count": 5
  },
  "fabrication_check": [
    {
      "field_key": "chief_complaint",
      "field_label": "主诉",
      "text": "咳嗽1周，伴低热",
      "anchor_segments": [
        {
          "segment_id": 2,
          "speaker": "患者",
          "text": "咳嗽三天了，晚上厉害，还有点发烧。"
        }
      ]
    },
    {
      "field_key": "present_illness",
      "field_label": "现病史",
      "text": "咳嗽1周，夜间为重，少量白痰，伴低热",
      "anchor_segments": [
        {
          "segment_id": 2,
          "speaker": "患者",
          "text": "咳嗽三天了，晚上厉害，还有点发烧。"
        },
        {
          "segment_id": 4,
          "speaker": "患者",
          "text": "白痰不多，精神还行。"
        }
      ]
    },
    {
      "field_key": "physical_examination",
      "field_label": "查体",
      "text": "体温37.8℃，双肺听诊未闻及明显干湿啰音",
      "anchor_segments": [
        {
          "segment_id": 3,
          "speaker": "医生",
          "text": "有痰吗？我量一下体温，再听听肺部。"
        }
      ]
    }
  ],
  "gold": {
    "id": "imcs21-dev-0001",
    "source_id": "00000001",
    "disease": "小儿咳嗽",
    "report": {
      "主诉": "咳嗽3天",
      "现病史": "咳嗽三天，夜间加重，伴发热",
      "辅助检查": "暂无",
      "既往史": "无特殊",
      "诊断": "急性支气管炎",
      "建议": "对症治疗"
    }
  },
  "first_sample_walk": {
    "edited_field_key": "past_history",
    "edited_field_label": "既往史",
    "edited_text": "（评测手填）对话未提及，医生复核时补填",
    "finalized": true,
    "diff": [
      {
        "field_key": "past_history",
        "draft_text": null,
        "final_text": "（评测手填）对话未提及，医生复核时补填"
      }
    ],
    "pdf_file": "imcs21-dev-0001.pdf",
    "pdf_size_bytes": "<pdf-bytes>"
  }
}
"""
)

PIN_PRODUCT_FAILED = (
    """{
  "sample_id": "imcs21-dev-0002",
  "source_id": "00000002",
  "disease": "小儿腹泻",
  "run_id": "run-pin",
  "impl": "fake",
  "model": null,
  "base_url": null,
  "consultation_id": "<cid>",
  "status": "failed",
  "error": "转写失败：剧本格式不合法：<tmp>/scripts/imcs21-dev-0002.json 缺少 segments 列表",
  "durations_ms": {
    "upload_to_draft_ready": "<ms>"
  },
  "segments": [],
  "draft": null,
  "contract": null,
  "anchor_stats": null,
  "fabrication_check": [],
  "gold": null,
  "first_sample_walk": null
}
"""
)

PIN_REPORT_MD = (
    """# 评测报告（骨架）— run-pin

- 运行时间：<ts>
- 抽取实现：fake（无模型，确定性假件）
- 样本：2 条（剧本目录 <tmp>/scripts，gold 目录 <tmp>/gold）
- 逐样本产物：本目录 `<sample_id>.json`（格式说明见 evals/run.py 模块 docstring，是 T4 离线重算评分的输入）
- 首样本定稿导出：`imcs21-dev-0001.pdf`（编辑字段 既往史 → 定稿 → 导出）

## 一、契约校验汇总

| 样本 | 状态 | schema | 锚点 | null 语义 | 非空字段 | 结论 |
|---|---|---|---|---|---|---|
| imcs21-dev-0001 | draft_ready | 通过 | 通过 | 通过 | 3/8 | 通过 |
| imcs21-dev-0002 | failed | — | — | — | — | 失败：转写失败：剧本格式不合法：<tmp>/scripts/imcs21-dev-0002.json 缺少 segments 列表 |

判读口径：schema=初稿符合 contracts/draft.schema.json；锚点=锚点均指向真实转写分段；null 语义=8 键恒在、对话未提及的字段为 null（ADR-0004 禁止编造）。

## 二、编造核对清单（供人工判读）

非空字段文本与其锚点分段原文并排。锚点即依据定位，本表不做自动语义判定；请医生在「医生判定」列逐行填写：**有依据 / 无依据**。

| 样本 | 字段 | 字段文本 | 依据（锚点分段原文） | 医生判定（待复核） |
|---|---|---|---|---|
| imcs21-dev-0001 | 主诉 | 咳嗽1周，伴低热 | [2] 患者：咳嗽三天了，晚上厉害，还有点发烧。 | （待复核） |
| imcs21-dev-0001 | 现病史 | 咳嗽1周，夜间为重，少量白痰，伴低热 | [2] 患者：咳嗽三天了，晚上厉害，还有点发烧。<br>[4] 患者：白痰不多，精神还行。 | （待复核） |
| imcs21-dev-0001 | 查体 | 体温37.8℃，双肺听诊未闻及明显干湿啰音 | [3] 医生：有痰吗？我量一下体温，再听听肺部。 | （待复核） |

## 三、think/format 结论（占位）

- think 模式结论：（待填：真机评测后按 backend/app/ollama_extractor.py 冒烟记录补结论）
- format（结构化输出）结论：（待填：契约 schema 作为 format 的可行性与稳定性）

## 四、35B / 8B 对照（占位）

T5 用 `--model` 分别以 35B 档 / 8B 档各跑一批后填写；数据来源为两个 run 目录的逐样本 JSON（run.json 的 impl/model 字段分组）。

| 指标 | 35B 档 | 8B 档 |
|---|---|---|
| 契约通过率 | 待填 | 待填 |
| 抽取调用耗时均值（ms） | 待填 | 待填 |
| 锚点剔除数（编造锚点） | 待填 | 待填 |
| 编造核对清单无依据行数 | 待填 | 待填 |

## 五、耗时统计（本批）

| 样本 | 上传→初稿就绪 (ms) | 抽取调用 (ms) |
|---|---|---|
| imcs21-dev-0001 | <ms> | <ms> |
| imcs21-dev-0002 | <ms> | （null） |
"""
)


def test_run_batch_artifacts_byte_identical_to_frozen_format(tmp_path):
    """#35 回归钉：跑批编排器经 RunDir 写侧落盘后，同一输入的 run.json /
    逐样本产物 / report.md 归一动态叶子后与重构前母版逐字节一致（键集、
    键序、嵌套、取值全冻结；draft_ready 与 failed 两形态、首样本走查、
    gold 对齐一并钉住）。"""
    from evals.run import run_batch

    scripts_dir = tmp_path / "scripts"
    write_script(scripts_dir, "imcs21-dev-0001")
    (scripts_dir / "imcs21-dev-0002.json").write_text(
        json.dumps(
            {
                "id": "imcs21-dev-0002", "source_id": "00000002", "disease": "小儿腹泻",
                "segments": "不是列表",  # 剧本转写器拒绝 → failed 样本（失败形态一并钉住）
            },
            ensure_ascii=False, indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    write_gold(tmp_path / "gold", "imcs21-dev-0001")

    run_batch(
        scripts_dir=scripts_dir,
        gold_dir=tmp_path / "gold",
        out_root=tmp_path / "runs",
        extractor=FakeExtractor(),
        impl="fake",
        run_id="run-pin",
    )
    run_dir = tmp_path / "runs" / "run-pin"

    # 三份 JSON 产物：落盘字节为 dump_json 规范形态；归一动态叶子后与母版逐字节一致
    for name, frozen in (
        ("run.json", PIN_RUN_JSON),
        ("imcs21-dev-0001.json", PIN_PRODUCT_DRAFT_READY),
        ("imcs21-dev-0002.json", PIN_PRODUCT_FAILED),
    ):
        raw = (run_dir / name).read_text(encoding="utf-8")
        payload = json.loads(raw)
        assert raw == _canonical_json(payload), f"{name} 落盘字节非 dump_json 规范形态"
        normalized = _canonical_json(_normalize_run_artifact(payload)).replace(str(tmp_path), "<tmp>")
        assert normalized == frozen, f"{name} 与重构前冻结母版不一致"

    # 报告骨架：时间戳行 / 耗时单元格 / 临时目录路径归一后逐字节一致
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    report = re.sub(r"运行时间：\S+", "运行时间：<ts>", report)
    report = re.sub(r"(?<=\| )\d+(\.\d+)?(?= \|)", "<ms>", report)
    assert report.replace(str(tmp_path), "<tmp>") == PIN_REPORT_MD


def test_run_batch_writes_through_run_dir_no_inline_artifact_construction():
    """#35 写侧收敛守卫：evals.run 源码不再内联构造产物 dict / 清单条目 /
    清单骨架（形状知识唯一源在 evals.run_dir；改回内联先红这里）。"""
    import inspect

    import evals.run as run_mod

    source = inspect.getsource(run_mod)
    for inline_literal in (
        '"first_sample_walk": None',  # 产物骨架 18 键字面量
        '"durations_ms": {}',
        '"contract_valid":',          # 清单样本条目
        '"result_file":',
        '"sample_count":',            # 清单骨架
        '"created_at":',
    ):
        assert inline_literal not in source, f"evals.run 重新内联构造：{inline_literal}"
