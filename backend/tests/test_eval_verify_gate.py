"""逐字段核验门（evals.verify_gate）测试：mock 判定传输，不打真模型。

被测缝（票 #29 / spec #26 T-C）：
- FieldVerifier —— 判定器与抽取模型解耦、可注入传输；单次调用覆盖一样本全部
  非空字段（请求形态 / 锚点支撑+字段归属双维判定 / prompt 崩溃谷填充复用
  score_semantic 的常量）
- gate_run —— 对 run 目录的后处理 pass：源目录逐字节不动、门控产物写新 run 目录、
  不过关字段降 null（对话未提及）并计数、draft_ready 不受阻塞、派生块
  （contract/fabrication_check/anchor_stats）按门控后初稿重算
- 缓存幂等 / 输出目录防护 / 判定失败中止不落盘 / CLI
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import evals.verify_gate as verify_gate
from evals.score import score_run as v1_score_run
from evals.score_semantic import JUDGE_CACHE_FILENAME, SemanticJudge, score_run_semantic, write_scores_v2
from evals.verify_gate import (
    DEFAULT_VERIFIER_MODEL,
    VERIFIER_PROMPT_VERSION,
    FieldVerifier,
    gate_run,
    main as gate_main,
    verifier_format_schema,
)

# ---------- 夹具：run 目录共享母版（真件场景包装，派生块填好）与 mock 判定传输 ----------

from eval_run_fixture import (
    OLLAMA_RUN_META,
    build_run_dir as _build_run_dir,
    dump,
    make_product as _make_product,
    value,
)

#: 核验门场景元信息：真件母版改 run_id（门控产物溯源断言引用 run-gatetest）。
GATE_RUN_META = {**OLLAMA_RUN_META, "run_id": "run-gatetest"}


def make_product(
    sample_id: str,
    *,
    draft: dict | None,
    gold_report: dict | None,
    disease: str = "小儿腹泻",
    status: str = "draft_ready",
) -> dict:
    return _make_product(
        sample_id, draft=draft, gold_report=gold_report, disease=disease,
        status=status, run_meta=GATE_RUN_META,
    )


def build_run_dir(tmp_path: Path, products: list[dict], run_id: str = "run-gatetest") -> Path:
    """源 run 目录：派生块（contract/fabrication_check/anchor_stats）与真实跑批
    产物同形填好（fill_derived），由共享母版经 run_dir 派生视图产出。"""
    return _build_run_dir(
        tmp_path, products, run_meta=GATE_RUN_META, run_id=run_id, fill_derived=True
    )


class FakeResponse:
    """仿 ollama ChatResponse：message.content 为 JSON 字符串。"""

    def __init__(self, content: str | None):
        self.message = type("Message", (), {"content": content})()


class RecordingTransport:
    """mock 判定传输：记录请求参数，按队列依次返回预设响应。"""

    def __init__(self, contents: list[str] | None = None, content: str | None = None):
        self.contents = list(contents) if contents is not None else [content]
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if not self.contents:
            raise AssertionError("mock 判定传输被意外多次调用")
        return FakeResponse(self.contents.pop(0))


class RaisingTransport:
    def __init__(self):
        self.calls = 0

    def __call__(self, **kwargs):
        self.calls += 1
        raise ConnectionError("核验服务不可达")


def verifier_item(field_key, anchor_supported=True, correct_field=True,
                  rationale="转写有依据且归属正确"):
    return {
        "field_key": field_key,
        "anchor_supported": anchor_supported,
        "correct_field": correct_field,
        "rationale": rationale,
    }


def verifier_content(items: list[dict]) -> str:
    return json.dumps({"fields": items}, ensure_ascii=False)


def make_verifier(content: str | None = None, contents: list[str] | None = None,
                  model: str = DEFAULT_VERIFIER_MODEL) -> FieldVerifier:
    transport = RecordingTransport(content=content) if content is not None \
        else RecordingTransport(contents=contents)
    return FieldVerifier(model=model, base_url="http://ollama.test:11434", transport=transport)


# 标准夹具组：g1 三个非空字段（通过/锚点无支撑/归属错位各一）；g2 全 null；g3 整样本失败
NULL_DRAFT = {key: None for key in (
    "chief_complaint", "present_illness", "past_history", "allergy_history",
    "physical_examination", "auxiliary_examination", "diagnosis", "treatment_plan",
)}


def gate_products() -> list[dict]:
    g1 = make_product(
        "g1",
        draft={
            "chief_complaint": value("又吐又泻3天", [1, 2]),     # 通过：双维均过
            "diagnosis": value("小儿肺炎", [1]),                 # 不通过：锚点无支撑
            "physical_examination": value("体温37.8℃", [2]),     # 不通过：归属错位（应归现病史）
            "present_illness": None, "past_history": None, "allergy_history": None,
            "auxiliary_examination": None, "treatment_plan": None,
        },
        gold_report={
            "主诉": "又吐又泻3天", "现病史": None, "既往史": None,
            "辅助检查": "暂无", "诊断": "急性支气管炎", "建议": None,
        },
    )
    g2 = make_product(
        "g2",
        draft=dict(NULL_DRAFT),
        gold_report={"主诉": "发热1天", "现病史": None, "既往史": None,
                     "辅助检查": None, "诊断": None, "建议": None},
    )
    g3 = make_product("g3", draft=None, gold_report={"主诉": "发热1天"}, status="failed")
    return [g1, g2, g3]


def g1_verifier_response() -> str:
    return verifier_content([
        verifier_item("chief_complaint", True, True, "转写两分段支撑主诉内容"),
        verifier_item("diagnosis", False, True, "转写未提及肺炎诊断结论"),
        verifier_item("physical_examination", True, False, "患者口述观察属现病史口径，查体应为空"),
    ])


def gate_field(payload: dict, sample_id: str, field_key: str) -> dict:
    sample = next(s for s in payload["samples"] if s["sample_id"] == sample_id)
    return next(f for f in sample["fields"] if f["field_key"] == field_key)


# ---------- 切片 1：判定器请求形态（单次调用覆盖全部非空字段，双维判定） ----------


def test_verifier_single_call_covers_all_nonempty_fields_with_expected_kwargs(tmp_path):
    source = build_run_dir(tmp_path, gate_products()[:1])  # 只留 g1
    verifier = make_verifier(g1_verifier_response())
    payload = gate_run(source, verifier=verifier)

    assert len(verifier.transport.calls) == 1  # 单次调用覆盖 g1 全部非空字段
    kwargs = verifier.transport.calls[0]
    assert kwargs["model"] == DEFAULT_VERIFIER_MODEL  # 判定器模型独立配置（与抽取解耦）
    assert kwargs["think"] is False
    assert kwargs["options"] == {"temperature": 0}
    assert kwargs["format"] == verifier_format_schema()

    system = kwargs["messages"][0]["content"]
    assert kwargs["messages"][0]["role"] == "system"
    for keyword in ("锚点支撑", "字段归属", "转写", "主诉", "辅助检查"):  # rubric 与字段口径
        assert keyword in system
    user = kwargs["messages"][1]["content"]
    assert kwargs["messages"][1]["role"] == "user"
    # 带编号转写分段进 prompt；初稿文本与提取锚点（仅供参考）同呈
    assert "[2] 患者: 又吐又泻了三天，晚上厉害，还有点发烧。" in user
    assert "又吐又泻3天" in user and "小儿肺炎" in user and "体温37.8℃" in user
    assert "提取锚点" in user and "[1][2]" in user
    assert payload["judge_status"]["judged_field_count"] == 3


def test_verifier_prompt_reuses_score_semantic_char_floor(tmp_path):
    """崩溃谷规避复用 #27 的常量与填充行（不重造），填充确定且不破坏内容。"""
    from evals import score_semantic

    assert verify_gate.PROMPT_CHAR_FLOOR is score_semantic.JUDGE_PROMPT_CHAR_FLOOR  # 同一常量对象
    assert verify_gate._PAD_LINE is score_semantic._JUDGE_PAD_LINE

    source = build_run_dir(tmp_path, gate_products()[:1])
    verifier = make_verifier(contents=[g1_verifier_response()])
    gate_run(source, verifier=verifier)

    user = verifier.transport.calls[0]["messages"][1]["content"]
    system = verifier.transport.calls[0]["messages"][0]["content"]
    assert len(system) + len(user) >= verify_gate.PROMPT_CHAR_FLOOR
    assert "又吐又泻3天" in user  # 填充不破坏原有内容
    # 确定性：同样输入的两次独立调用 user prompt 逐字节一致
    again = make_verifier(contents=[g1_verifier_response()])
    gate_run(source, verifier=again, refresh=True)
    assert again.transport.calls[0]["messages"][1]["content"] == user


def test_verifier_format_schema_constrains_both_dimensions():
    schema = verifier_format_schema()
    item = schema["properties"]["fields"]["items"]
    keys = item["properties"]["field_key"]["enum"]
    assert "chief_complaint" in keys and "physical_examination" in keys
    assert item["properties"]["anchor_supported"]["type"] == "boolean"
    assert item["properties"]["correct_field"]["type"] == "boolean"
    assert set(item["required"]) == {"field_key", "anchor_supported", "correct_field", "rationale"}


# ---------- 切片 2：门控应用 —— 降 null + 计数，draft_ready 不受阻塞 ----------


def test_gate_nulls_failing_fields_keeps_passing_and_records_judgments(tmp_path):
    source = build_run_dir(tmp_path, gate_products())
    out = tmp_path / "run-gatetest-gated"
    payload = gate_run(source, out_dir=out, verifier=make_verifier(g1_verifier_response()))

    gated = json.loads((out / "g1.json").read_text(encoding="utf-8"))
    # 不过关字段降 null（「对话未提及」的产物表示即 null），过关字段原样保留
    assert gated["draft"]["chief_complaint"] == value("又吐又泻3天", [1, 2])
    assert gated["draft"]["diagnosis"] is None
    assert gated["draft"]["physical_examination"] is None
    assert gated["status"] == "draft_ready"  # 门控不阻塞 draft_ready
    assert gated["durations_ms"] == json.loads(
        (source / "g1.json").read_text(encoding="utf-8")
    )["durations_ms"]

    # 逐字段判定 + 理由落 run 产物（verify_gate 块）
    block = gated["verify_gate"]
    assert block["judge_model"] == DEFAULT_VERIFIER_MODEL
    assert block["prompt_version"] == VERIFIER_PROMPT_VERSION
    by_key = {f["field_key"]: f for f in block["fields"]}
    assert by_key["chief_complaint"]["action"] == "kept"
    assert by_key["chief_complaint"]["verdict"] == "通过"
    assert by_key["diagnosis"]["action"] == "nulled"
    assert by_key["diagnosis"]["anchor_supported"] is False
    assert "转写未提及" in by_key["diagnosis"]["rationale"]
    assert by_key["physical_examination"]["correct_field"] is False
    assert by_key["physical_examination"]["action"] == "nulled"
    # 降 null 字段的原文保留在判定记录里（误杀审计线索）
    assert by_key["diagnosis"]["model_text"] == "小儿肺炎"

    # 门控计数
    counts = payload["counts"]
    assert counts["nonempty_entry_count"] == 3
    assert counts["kept_count"] == 1 and counts["nulled_count"] == 2
    assert counts["nulled_by_dimension"] == {
        "anchor_unsupported_only": 1, "wrong_field_only": 1, "both": 0,
    }
    # 全 null 样本零调用、失败样本原样复制
    g2 = json.loads((out / "g2.json").read_text(encoding="utf-8"))
    assert g2["verify_gate"]["judged"] is False and g2["draft"] == dict(NULL_DRAFT)
    g3 = json.loads((out / "g3.json").read_text(encoding="utf-8"))
    assert g3["status"] == "failed" and g3["draft"] is None
    assert payload["judge_status"]["judged_sample_count"] == 1


def test_gated_product_recomputes_derived_blocks(tmp_path):
    source = build_run_dir(tmp_path, gate_products()[:1])
    out = tmp_path / "run-gatetest-gated"
    gate_run(source, out_dir=out, verifier=make_verifier(g1_verifier_response()))
    gated = json.loads((out / "g1.json").read_text(encoding="utf-8"))

    # 契约按门控后初稿重算（null 合法，仍通过）
    assert gated["contract"]["valid"] is True
    assert gated["contract"]["null_semantics"]["ok"] is True
    # 编造核对清单只剩保留字段（与门控后非空字段一致）
    assert [row["field_key"] for row in gated["fabrication_check"]] == ["chief_complaint"]
    assert gated["fabrication_check"][0]["anchor_segments"][0]["segment_id"] == 1
    # 锚点计数重算；抽取期计数器（如有）原样保留
    stats = gated["anchor_stats"]
    assert stats["segment_count"] == 2
    assert stats["nonempty_field_count"] == 1 and stats["null_field_count"] == 7


def test_source_run_untouched_and_gated_run_is_scoreable(tmp_path):
    source = build_run_dir(tmp_path, gate_products())
    before = {p.name: p.read_bytes() for p in sorted(source.iterdir())}
    out = tmp_path / "run-gatetest-gated"
    gate_run(source, out_dir=out, verifier=make_verifier(g1_verifier_response()))

    # 源 run 目录逐字节不动（A/B 对照组的红线）
    after = {p.name: p.read_bytes() for p in sorted(source.iterdir())}
    assert after == before

    # 门控 run.json：run_id 更新 + verify_gate 元数据；产物可被 v1/v2 评分直接消费
    manifest = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == "run-gatetest-gated"
    assert manifest["verify_gate"]["source_run_id"] == "run-gatetest"
    assert manifest["verify_gate"]["judge_model"] == DEFAULT_VERIFIER_MODEL
    assert manifest["samples"][0]["contract_valid"] is True

    source_v1 = v1_score_run(source)["summary"]["overall"]
    gated_v1 = v1_score_run(out)["summary"]["overall"]
    # 查体（gold 期望空）由源批的编造变为门控后的 null 正确 → v1 编造数下降
    assert v1_score_run(source)["summary"]["overall"]["fabrication_count"] == 1
    assert gated_v1["fabrication_count"] == 0
    # 诊断降 null → 遗漏（错，不进命中），主诉保留命中
    g1_fields = {f["field_key"]: f for f in v1_score_run(out)["samples"][0]["fields"]}
    assert "遗漏" in g1_fields["diagnosis"]["rule"]
    assert g1_fields["chief_complaint"]["verdict"] == "命中"
    assert g1_fields["physical_examination"]["verdict"] == "命中"
    assert gated_v1["valid"] == source_v1["valid"]  # 分母不变（降 null 仍是有效评分项）

    # v2 判定层入口同样可直接消费门控产物（显式跳过判定层的形态）
    v2 = score_run_semantic(out, judge=None)
    assert v2["judge_status"]["reason"] == "explicitly-skipped"
    assert v2["summary"]["semantic"]["valid"] == gated_v1["valid"]


# ---------- 切片 3：失败处置与输出目录防护 ----------


def test_transport_failure_after_retry_aborts_without_out_dir(tmp_path):
    source = build_run_dir(tmp_path, gate_products())
    out = tmp_path / "run-gatetest-gated"
    transport = RaisingTransport()
    verifier = FieldVerifier(model=DEFAULT_VERIFIER_MODEL,
                             base_url="http://ollama.test:11434", transport=transport)

    with pytest.raises(verify_gate.VerifierUnavailableError, match="不可达"):
        gate_run(source, out_dir=out, verifier=verifier)

    assert transport.calls == 2  # 失败重试一次后中止
    assert not out.exists()      # 不落半成品门控目录（静默不门控比报错更危险）
    assert not any(source.glob("*gated*"))


def test_invalid_verifier_response_raises_and_aborts(tmp_path):
    source = build_run_dir(tmp_path, gate_products()[:1])
    for bad in ("不是 JSON", verifier_content([verifier_item("chief_complaint")])):
        verifier = make_verifier(contents=[bad, bad])  # 非 JSON / 缺条目
        with pytest.raises(verify_gate.VerifierUnavailableError):
            gate_run(source, verifier=verifier)


def test_out_dir_guards_refuse_source_and_foreign_dirs(tmp_path):
    source = build_run_dir(tmp_path, gate_products()[:1])
    # 门控输出不得指向源 run 目录（原地改 baseline 是红线）
    with pytest.raises(ValueError, match="源"):
        gate_run(source, out_dir=source, verifier=make_verifier(g1_verifier_response()))
    # 已存在且非本源 run 的门控产物 → 拒绝
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    dump(foreign / "keep.txt", {"x": 1})
    with pytest.raises(FileExistsError):
        gate_run(source, out_dir=foreign, verifier=make_verifier(g1_verifier_response()))
    assert (foreign / "keep.txt").exists()


def snapshot(directory):
    return {p.name: p.read_bytes() for p in directory.iterdir()}


@pytest.mark.parametrize('sample_id', ['run', 'SCORES-v2', 'judge-v2-cache', 'verifier-gate-cache',
                                       'verify-gate', 'G1', 'two words', '', 'nul', None])
def test_derived_names_validated_before_verification(tmp_path, sample_id):
    source = build_run_dir(tmp_path, gate_products()[:2])
    out = tmp_path / 'derived'
    gate_run(source, out_dir=out, verifier=make_verifier(g1_verifier_response()))
    product = json.loads((source / 'g2.json').read_bytes())
    dump(source / 'g2.json', {**product, 'sample_id': sample_id})
    before = snapshot(source), snapshot(out)
    verifier = make_verifier(contents=[])
    with pytest.raises(ValueError, match='sample_id'):
        gate_run(source, out_dir=out, verifier=verifier)
    assert verifier.transport.calls == []
    assert (snapshot(source), snapshot(out)) == before


@pytest.mark.parametrize("changed", [None, "verdict", "gold"])
def test_scored_gate_rerun(tmp_path, changed):
    product = gate_products()[0]
    walk = {"pdf_file": "walk.pdf"}
    product["first_sample_walk"] = walk
    source = build_run_dir(tmp_path, [product])
    (source / "walk.pdf").write_bytes(b"synthetic PDF")
    original = snapshot(source)
    out = tmp_path / "derived"
    gate_run(source, out_dir=out, verifier=make_verifier(g1_verifier_response()))
    assert json.loads((out / "g1.json").read_bytes())["first_sample_walk"] == walk
    assert json.loads((out / "run.json").read_bytes())["samples"][0]["pdf_file"] is None
    assert not (out / "walk.pdf").exists()
    judgment = {"field_key": "chief_complaint", "verdict": "命中", "rationale": "一致",
                "gold_entities": ["呕吐"], "model_entities": ["呕吐"],
                "matched_pairs": [{"gold": "呕吐", "model": "呕吐"}],
                "transcript_grounded": True, "fabrication_severity": "none"}
    judge = SemanticJudge(transport=RecordingTransport(content=verifier_content([judgment])))
    write_scores_v2(out, score_run_semantic(out, judge=judge))
    scored = snapshot(out)
    assert {"scores-v2.json", "scores-v2.md", JUDGE_CACHE_FILENAME} <= scored.keys()
    if changed == "gold":
        product = json.loads((source / "g1.json").read_bytes())
        product["gold"]["report"]["主诉"] = "合成参考答案"
        dump(source / "g1.json", product)
        original = snapshot(source)
        verifier = make_verifier(contents=[])
        with pytest.raises(FileExistsError, match="新目录"):
            gate_run(source, out_dir=out, verifier=verifier)
        assert verifier.transport.calls == []
    elif changed == "verdict":
        response = json.loads(g1_verifier_response())
        response["fields"][0]["anchor_supported"] = False
        with pytest.raises(FileExistsError, match="新目录"):
            gate_run(source, out_dir=out, verifier=make_verifier(json.dumps(response)), refresh=True)
    else:
        verifier = make_verifier(contents=[])
        gate_run(source, out_dir=out, verifier=verifier)
        assert verifier.transport.calls == []
    assert snapshot(out) == scored
    assert snapshot(source) == original


@pytest.mark.parametrize("existing", [False, True])
def test_render_failure_does_not_publish(tmp_path, monkeypatch, existing):
    source = build_run_dir(tmp_path, gate_products()[:1])
    out = tmp_path / "derived"
    if existing:
        gate_run(source, out_dir=out, verifier=make_verifier(g1_verifier_response()))
        (out / "keep").write_bytes(b"existing")
        before = snapshot(out)

    def fail(payload):
        raise OSError("synthetic render failure")

    monkeypatch.setattr(verify_gate, "render_gate_markdown", fail)
    with pytest.raises(OSError, match="render failure"):
        gate_run(source, out_dir=out, verifier=make_verifier(g1_verifier_response()))
    if existing:
        assert snapshot(out) == before
    else:
        assert not out.exists()


def test_rerun_reuses_cache_zero_calls_byte_identical(tmp_path):
    source = build_run_dir(tmp_path, gate_products())
    out = tmp_path / "run-gatetest-gated"
    gate_run(source, out_dir=out, verifier=make_verifier(g1_verifier_response()))
    first = {p.name: p.read_bytes() for p in sorted(out.iterdir())}
    assert (out / "verifier-gate-cache.json").is_file()

    # 第二次：全新传输（零调用）→ 产物逐字节一致（允许对既有门控输出重做）
    second = make_verifier(contents=[])
    payload = gate_run(source, out_dir=out, verifier=second)
    assert second.transport.calls == []
    assert {p.name: p.read_bytes() for p in sorted(out.iterdir())} == first
    assert payload["counts"]["nulled_count"] == 2


# ---------- 切片 4：fabrication_check 对照与产物形态 ----------


def test_gate_products_carry_fabrication_check_cross_rows(tmp_path):
    source = build_run_dir(tmp_path, gate_products()[:1])
    out = tmp_path / "run-gatetest-gated"
    payload = gate_run(source, out_dir=out, verifier=make_verifier(g1_verifier_response()))

    # 门控明细行 = 源 run fabrication_check 的非空字段行（同一组行 + 门控判定列）
    source_product = json.loads((source / "g1.json").read_text(encoding="utf-8"))
    fc_keys = [row["field_key"] for row in source_product["fabrication_check"]]
    assert fc_keys == ["chief_complaint", "physical_examination", "diagnosis"]  # DRAFT_FIELD_KEYS 序
    payload_keys = [f["field_key"] for f in payload["samples"][0]["fields"]]
    assert payload_keys == fc_keys
    assert payload["samples"][0]["cross_reference"] == {
        "source_fabrication_check_rows": 3,
        "nulled_rows": 2,
        "kept_rows": 1,
    }

    md = (out / "verify-gate.md").read_text(encoding="utf-8")
    assert "核验门" in md and "判定明细" in md
    assert "fabrication_check" in md or "编造核对" in md  # 对照来源注明
    for line in md.splitlines():
        if line.startswith("|"):
            assert "\n" not in line and line.count("|") >= 3

    data = json.loads((out / "verify-gate.json").read_text(encoding="utf-8"))
    assert data["source_run_id"] == "run-gatetest"
    assert data["rules"]["pass_rule"]
    assert data["rules"]["prompt_version"] == VERIFIER_PROMPT_VERSION
    assert data["judge_status"]["available"] is True


# ---------- 切片 5：CLI ----------


def test_cli_writes_gated_products_with_injected_verifier(tmp_path, monkeypatch, capsys):
    source = build_run_dir(tmp_path, gate_products())
    verifier = make_verifier(g1_verifier_response())
    monkeypatch.setattr("evals.verify_gate.build_default_verifier",
                        lambda model, base_url, timeout_s: verifier)

    gate_main([str(source)])

    out = source.parent / "run-gatetest-gated"  # 默认输出 = <源目录名>-gated
    assert (out / "verify-gate.json").is_file()
    assert (out / "verify-gate.md").is_file()
    gated = json.loads((out / "g1.json").read_text(encoding="utf-8"))
    assert gated["draft"]["diagnosis"] is None
    out_text = capsys.readouterr().out
    assert "核验门" in out_text and "降 null" in out_text
    assert str(out) in out_text


def test_cli_flags_model_refresh_and_missing_source_exit(tmp_path, monkeypatch, capsys):
    source = build_run_dir(tmp_path, gate_products())
    captured = {}

    def capture_factory(model, base_url, timeout_s):
        captured.update(model=model, base_url=base_url)
        return make_verifier(g1_verifier_response(), model=model)

    monkeypatch.setattr("evals.verify_gate.build_default_verifier", capture_factory)
    gate_main([str(source), "--model", "qwen3:8b", "--base-url", "http://ollama.test:11434"])
    assert captured["model"] == "qwen3:8b"
    payload = json.loads(
        (source.parent / "run-gatetest-gated" / "verify-gate.json").read_text(encoding="utf-8")
    )
    assert payload["judge_status"]["model"] == "qwen3:8b"

    with pytest.raises(SystemExit) as excinfo:
        gate_main([str(tmp_path / "nope")])
    assert excinfo.value.code == 2
