"""评分第二口径（evals.score_semantic）测试：mock 判定传输，不打真模型。

被测缝：
- SemanticJudge —— 判定层单次调用覆盖一样本全部双非空字段（请求形态/档位判定/
  实体证据/编造严重度），传输可注入（RecordingTransport 套路，同 test_ollama_extractor）
- score_run_semantic —— v1 确定层逐字节复用（null 纪律沿用）、语义口径汇总、
  幻觉率（per-entry + major/minor）、实体 micro-F1、优雅降级、幂等缓存
- render_v2_markdown / write_scores_v2 / main —— 三口径并列报告与 CLI
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.score import score_run as v1_score_run
from evals.score_semantic import (
    DEFAULT_JUDGE_MODEL,
    JUDGE_PROMPT_VERSION,
    SemanticJudge,
    judge_format_schema,
    main as semantic_main,
    score_run_semantic,
    write_scores_v2,
)

# ---------- 夹具：run 目录共享母版（真件场景包装）与 mock 判定传输 ----------

from eval_run_fixture import (
    OLLAMA_RUN_META,
    build_run_dir as _build_run_dir,
    dump,
    make_product as _make_product,
    value,
)


def make_product(
    sample_id: str,
    *,
    draft: dict | None,
    gold_report: dict | None,
    disease: str = "小儿腹泻",
    status: str = "draft_ready",
) -> dict:
    """真件场景母版（35B 模型配置，两分段转写）：共享 make_product 的场景包装。"""
    return _make_product(
        sample_id, draft=draft, gold_report=gold_report, disease=disease,
        status=status, run_meta=OLLAMA_RUN_META,
    )


def build_run_dir(tmp_path: Path, products: list[dict], run_id: str = "run-v2test") -> Path:
    return _build_run_dir(tmp_path, products, run_meta=OLLAMA_RUN_META, run_id=run_id)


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
        raise ConnectionError("判定服务不可达")


def judge_item(field_key, verdict="命中", gold_entities=(), model_entities=(), pairs=(),
               grounded=True, severity="none", rationale="同义改写，语义一致"):
    return {
        "field_key": field_key,
        "verdict": verdict,
        "rationale": rationale,
        "gold_entities": list(gold_entities),
        "model_entities": list(model_entities),
        "matched_pairs": [{"gold": g, "model": m} for g, m in pairs],
        "transcript_grounded": grounded,
        "fabrication_severity": severity,
    }


def judge_content(items: list[dict]) -> str:
    return json.dumps({"fields": items}, ensure_ascii=False)


# 标准夹具组：j1 覆盖双非空三档 + 查体编造；j2 全 null 预测（无判定条目）；j3 整样本跳过
NULL_DRAFT = {key: None for key in (
    "chief_complaint", "present_illness", "past_history", "allergy_history",
    "physical_examination", "auxiliary_examination", "diagnosis", "treatment_plan",
)}


def v2_products() -> list[dict]:
    j1 = make_product(
        "j1",
        draft={
            "chief_complaint": value("又吐又泻"),          # v1 错（无重叠）；判定层命中
            "present_illness": value("腹泻3天伴发热"),      # v1 部分；判定层部分
            "diagnosis": value("小儿肺炎"),                 # v1/判定层均错；判定层另判无转写依据
            "physical_examination": value("体温37.8℃"),    # gold 无查体 → v1 编造
            "past_history": None, "allergy_history": None,
            "auxiliary_examination": None, "treatment_plan": None,
        },
        gold_report={
            "主诉": "腹泻伴呕吐", "现病史": "腹泻三天，夜间加重，伴发热，精神可",
            "既往史": None, "辅助检查": "暂无", "诊断": "急性支气管炎", "建议": None,
        },
    )
    j2 = make_product(
        "j2",
        draft=dict(NULL_DRAFT),
        gold_report={"主诉": "发热1天", "现病史": None, "既往史": None,
                     "辅助检查": None, "诊断": None, "建议": None},
    )
    j3 = make_product("j3", draft=None, gold_report={"主诉": "发热1天"}, status="failed")
    return [j1, j2, j3]


def j1_judge_response() -> str:
    """j1 的判定层响应：单次调用覆盖全部 4 个模型非空条目（3 双非空 + 查体）。"""
    return judge_content([
        judge_item("chief_complaint", "命中",
                   ["腹泻", "呕吐"], ["泻", "吐"], [("腹泻", "泻"), ("呕吐", "吐")]),
        judge_item("present_illness", "部分",
                   ["腹泻", "3天", "夜间加重", "发热", "精神可"], ["腹泻", "3天", "发热"],
                   [("腹泻", "腹泻"), ("3天", "3天"), ("发热", "发热")]),
        judge_item("diagnosis", "错", ["急性支气管炎"], ["小儿肺炎"], [],
                   grounded=False, severity="major", rationale="诊断与 gold 不符且转写无依据"),
        judge_item("physical_examination", "错", [], [], [],
                   grounded=False, severity="minor", rationale="转写未提及体温数值"),
    ])


def make_judge(content: str | None = None, contents: list[str] | None = None,
               model: str = DEFAULT_JUDGE_MODEL) -> SemanticJudge:
    transport = RecordingTransport(content=content) if content is not None \
        else RecordingTransport(contents=contents)
    return SemanticJudge(model=model, base_url="http://ollama.test:11434", transport=transport)


def field_of(payload: dict, sample_id: str, field_key: str) -> dict:
    sample = next(s for s in payload["samples"] if s["sample_id"] == sample_id)
    return next(f for f in sample["fields"] if f["field_key"] == field_key)


# ---------- 切片 1：判定层请求形态（单次调用覆盖一样本全部双非空字段） ----------


def test_judge_single_call_covers_all_nonempty_fields_with_expected_kwargs(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products()[:1])  # 只留 j1
    judge = make_judge(j1_judge_response())
    payload = score_run_semantic(run_dir, judge=judge)

    assert len(judge.transport.calls) == 1  # 单次调用覆盖 j1 全部模型非空字段
    kwargs = judge.transport.calls[0]
    assert kwargs["model"] == DEFAULT_JUDGE_MODEL
    assert kwargs["think"] is False  # 关 thinking 提速（#19 已验证安全）
    assert kwargs["options"] == {"temperature": 0}
    assert kwargs["format"] == judge_format_schema()

    system = kwargs["messages"][0]["content"]
    assert kwargs["messages"][0]["role"] == "system"
    for keyword in ("命中", "部分", "错", "major", "转写", "语义"):  # rubric 关键词
        assert keyword in system
    user = kwargs["messages"][1]["content"]
    assert kwargs["messages"][1]["role"] == "user"
    # 转写分段带编号进 prompt；gold 与初稿文本同呈；gold 空条目显式标注
    assert "[2] 患者: 又吐又泻了三天，晚上厉害，还有点发烧。" in user
    assert "腹泻伴呕吐" in user and "又吐又泻" in user
    assert "体温37.8℃" in user and "gold" in user and "为空" in user


def test_judge_prompt_padded_to_server_safe_floor_deterministically(tmp_path):
    """服务端 bug 规避：system+user 总长不足安全下限时用无操作指令行确定性填充。

    qwen3.6:35b-a3b @ Ollama 0.35.0 对落在约 2600–4200 字符（~1700–2900 token）
    区间的 prompt 确定性触发 CUDA illegal memory access（2026-10-03 实测：短
    prompt 全崩、≥4200 字符 benign 与 ~5900 字符真实载荷全过）——填充到下限
    让 prompt 走多批处理路径避开崩溃谷。
    """
    from evals.score_semantic import JUDGE_PROMPT_CHAR_FLOOR, _judge_system_prompt

    run_dir = build_run_dir(tmp_path, v2_products()[:1])
    judge = make_judge(contents=[j1_judge_response()])
    score_run_semantic(run_dir, judge=judge)

    user = judge.transport.calls[0]["messages"][1]["content"]
    system = judge.transport.calls[0]["messages"][0]["content"]
    assert len(system) + len(user) >= JUDGE_PROMPT_CHAR_FLOOR
    assert "又吐又泻" in user  # 填充不破坏原有内容
    # 确定性：同样输入的两次独立调用，user prompt 逐字节一致（缓存键稳定的前提）
    again = make_judge(contents=[j1_judge_response()])
    score_run_semantic(run_dir, judge=again, refresh_judge=True)
    assert again.transport.calls[0]["messages"][1]["content"] == user


def test_judge_format_schema_constrains_enums_for_structured_output():
    schema = judge_format_schema()
    item = schema["properties"]["fields"]["items"]
    keys = item["properties"]["field_key"]["enum"]
    assert "chief_complaint" in keys and "physical_examination" in keys
    assert item["properties"]["verdict"]["enum"] == ["命中", "部分", "错"]
    assert item["properties"]["fabrication_severity"]["enum"] == ["major", "minor", "none"]
    assert set(item["required"]) == {
        "field_key", "verdict", "rationale", "gold_entities", "model_entities",
        "matched_pairs", "transcript_grounded", "fabrication_severity",
    }


def test_samples_without_nonempty_fields_make_no_judge_call(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products()[1:])  # j2 全 null + j3 跳过
    judge = make_judge(contents=[])
    payload = score_run_semantic(run_dir, judge=judge)

    assert judge.transport.calls == []  # 无模型非空字段 → 零调用
    assert payload["judge_status"]["available"] is True
    assert payload["judge_status"]["judged_sample_count"] == 0


# ---------- 切片 2：语义口径 —— 判定层档位替换双非空，null 纪律沿用 v1 ----------


def test_semantic_verdicts_and_null_discipline_carried_from_v1(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products())
    payload = score_run_semantic(run_dir, judge=make_judge(contents=[j1_judge_response()]))
    v1 = v1_score_run(run_dir)

    # 双非空字段：语义档来自判定层
    cc = field_of(payload, "j1", "chief_complaint")
    assert cc["verdict"] == "命中" and cc["verdict_source"] == "judge"
    assert cc["v1_verdict"] == "错"  # v1 字符口径误判同义改写，判定层纠正
    assert cc["judge"]["verdict"] == "命中"
    pi = field_of(payload, "j1", "present_illness")
    assert pi["verdict"] == "部分" and pi["verdict_source"] == "judge"
    dx = field_of(payload, "j1", "diagnosis")
    assert dx["verdict"] == "错" and dx["verdict_source"] == "judge"

    # null 纪律字段：v1 判定原样沿用（不进判定层档位）
    tp = field_of(payload, "j1", "treatment_plan")
    assert tp["verdict"] == "命中" and tp["verdict_source"] == "v1"
    assert tp["judge"] is None  # 模型 null 的字段不进判定调用
    ax = field_of(payload, "j1", "auxiliary_examination")
    assert ax["verdict"] == "命中" and "null正确" in ax["v1_rule"]
    pe = field_of(payload, "j1", "physical_examination")
    assert pe["verdict"] == "错" and pe["verdict_source"] == "v1"
    assert pe["fabricated"] is True and pe["judge"] is not None  # 档位 v1，仍获严重度评定

    # 遗漏（gold 非空模型 null）与整样本跳过沿用 v1
    j2cc = field_of(payload, "j2", "chief_complaint")
    assert j2cc["verdict"] == "错" and "遗漏" in j2cc["v1_rule"] and j2cc["judge"] is None
    j3 = next(s for s in payload["samples"] if s["sample_id"] == "j3")
    assert j3["scored"] is False and j3["skip_reason"]

    # 汇总：j1 语义计数 = 命中4/部分1/错2/不评1；分母沿用 v1 有效评分
    j1 = next(s for s in payload["samples"] if s["sample_id"] == "j1")
    assert j1["counts"] == {"命中": 4, "部分": 1, "错": 2, "不评": 1}
    semantic = payload["summary"]["semantic"]
    assert semantic["valid"] == payload["summary"]["v1_strict"]["valid"]
    assert semantic["counts"]["命中"] == 10  # j1 4 + j2 6（五个 gold 空字段 null 正确 + 查体）
    # v1 数字直接引用：与独立跑 score.score_run 的结果一致
    assert payload["summary"]["v1_strict"]["hit_rate"] == v1["summary"]["overall"]["hit_rate"]


def test_v1_products_untouched_and_deterministic_layer_identical(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products())
    v1_payload = v1_score_run(run_dir)
    payload = score_run_semantic(run_dir, judge=make_judge(contents=[j1_judge_response()]))

    # v1 确定层逐字段判定与单独运行 score.score_run 完全一致（判定逻辑零改动）
    for v2_sample, v1_sample in zip(payload["samples"], v1_payload["samples"]):
        for v2_field, v1_field in zip(v2_sample["fields"], v1_sample["fields"]):
            assert v2_field["v1_verdict"] == v1_field["verdict"]
            assert v2_field["v1_rule"] == v1_field["rule"]
            assert v2_field["fabricated"] == v1_field["fabricated"]


# ---------- 切片 3：幻觉率（per-entry）与严重度 ----------


def test_hallucination_rate_per_entry_with_major_minor_severity(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products())
    payload = score_run_semantic(run_dir, judge=make_judge(contents=[j1_judge_response()]))
    hall = payload["summary"]["hallucination"]

    # 非空字段条目：j1 主诉/现病史/诊断/查体 = 4；j2/j3 无非空条目
    assert hall["nonempty_entry_count"] == 4
    # 编造 = v1 fabricated（查体）+ 判定层判无转写依据（诊断）= 2
    assert hall["fabrication_count"] == 2
    assert hall["rate"] == pytest.approx(2 / 4, abs=1e-4)
    assert hall["major_count"] == 1 and hall["major_rate"] == pytest.approx(1 / 4, abs=1e-4)
    assert hall["minor_count"] == 1

    items = {(row["sample_id"], row["field_key"]): row for row in hall["items"]}
    pe = items[("j1", "physical_examination")]
    assert pe["source"] == "v1-null-discipline" and pe["severity"] == "minor"
    dx = items[("j1", "diagnosis")]
    assert dx["source"] == "judge-ungrounded" and dx["severity"] == "major"
    # 有转写依据的双非空条目（主诉/现病史）不计编造
    assert ("j1", "chief_complaint") not in items


# ---------- 切片 4：实体级 relaxed micro-F1 ----------


def test_entity_micro_f1_from_judge_evidence(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products())
    payload = score_run_semantic(run_dir, judge=make_judge(contents=[j1_judge_response()]))
    entity = payload["summary"]["entity"]

    # 只汇总权威判定条目（主诉/现病史/诊断）；查体条目的实体（空）不进 F1
    assert entity["gold_entity_count"] == 8
    assert entity["model_entity_count"] == 6
    assert entity["matched_pair_count"] == 5
    assert entity["precision"] == pytest.approx(5 / 6, abs=1e-4)
    assert entity["recall"] == pytest.approx(5 / 8, abs=1e-4)
    assert entity["f1"] == pytest.approx(5 / 7, abs=1e-4)


def test_null_predictions_reported_as_independent_category(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products())
    payload = score_run_semantic(run_dir, judge=make_judge(contents=[j1_judge_response()]))
    null_cat = payload["summary"]["null_category"]

    assert null_cat["correct_count"] == 9   # gold 期望空且模型 null：j1 3（既往史/辅检空表述/
    #  建议）+ j2 6（除主诉外全部）
    assert null_cat["omission_count"] == 1  # j2 主诉：gold 非空模型 null
    assert null_cat["fabricated_count"] == 1  # j1 查体：gold 期望空而模型非空


# ---------- 切片 5：优雅降级（传输不可用 / 响应不合法） ----------


def test_graceful_degradation_when_transport_fails(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products())
    transport = RaisingTransport()
    judge = SemanticJudge(model=DEFAULT_JUDGE_MODEL, base_url="http://ollama.test:11434",
                          transport=transport)

    payload = score_run_semantic(run_dir, judge=judge)  # 不抛异常

    status = payload["judge_status"]
    assert status["available"] is False
    assert status["reason"] and "不可达" in status["reason"]
    assert status["judged_field_count"] == 0
    # 产物退化为仅确定层：语义口径 = v1 数字，实体口径无值
    assert payload["summary"]["semantic"]["hit_rate"] == \
        payload["summary"]["v1_strict"]["hit_rate"]
    assert payload["summary"]["entity"] is None
    # v1 编造仍计入幻觉，严重度未定级
    hall = payload["summary"]["hallucination"]
    assert hall["fabrication_count"] == 1
    assert hall["items"][0]["severity"] is None
    # 重试一次后才降级
    assert transport.calls == 2
    # 降级不留缓存（下次可重试判定层）
    assert not (run_dir / "judge-v2-cache.json").exists()


def test_degradation_on_invalid_judge_response(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products()[:1])
    for bad in ("不是 JSON", judge_content([judge_item("diagnosis")])):  # 非 JSON / 缺条目
        judge = make_judge(contents=[bad, bad])
        payload = score_run_semantic(run_dir, judge=judge)
        assert payload["judge_status"]["available"] is False


def test_extra_unknown_field_in_judge_response_is_ignored(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products()[:1])
    extra = judge_content(
        [judge_item("chief_complaint", "命中"), judge_item("present_illness", "部分"),
         judge_item("diagnosis", "错"), judge_item("physical_examination", "错"),
         judge_item("treatment_plan", "命中")]
    )
    payload = score_run_semantic(run_dir, judge=make_judge(contents=[extra, extra]))
    tp = field_of(payload, "j1", "treatment_plan")
    assert tp["verdict_source"] == "v1"  # 未知条目不改变 v1 档位
    assert payload["summary"]["semantic"]["counts"]["部分"] == 1


# ---------- 切片 6：幂等（判定缓存）与显式跳过 ----------


def test_idempotent_rerun_reuses_judge_cache_byte_identical(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products())
    first = make_judge(contents=[j1_judge_response()])
    score_run_semantic(run_dir, judge=first)
    write_scores_v2(run_dir, score_run_semantic(run_dir, judge=first))
    first_json = (run_dir / "scores-v2.json").read_bytes()
    first_md = (run_dir / "scores-v2.md").read_bytes()

    assert (run_dir / "judge-v2-cache.json").is_file()

    # 第二次：全新传输（零调用）→ 产物逐字节一致
    second = make_judge(contents=[])
    payload = score_run_semantic(run_dir, judge=second)
    write_scores_v2(run_dir, payload)
    assert second.transport.calls == []
    assert (run_dir / "scores-v2.json").read_bytes() == first_json
    assert (run_dir / "scores-v2.md").read_bytes() == first_md

    # 显式刷新：重调判定层，结果仍一致（mock 响应相同）
    refreshed = make_judge(contents=[j1_judge_response()])
    score_run_semantic(run_dir, judge=refreshed, refresh_judge=True)
    assert len(refreshed.transport.calls) == 1


def test_no_judge_explicit_skip_is_marked(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products())
    payload = score_run_semantic(run_dir)  # judge=None → 显式跳过判定层

    assert payload["judge_status"]["available"] is False
    assert payload["judge_status"]["reason"] == "explicitly-skipped"
    assert payload["summary"]["semantic"]["hit_rate"] == \
        payload["summary"]["v1_strict"]["hit_rate"]
    assert not (run_dir / "judge-v2-cache.json").exists()


# ---------- 切片 7：规则常量同源落盘与三口径 md 报告 ----------


def test_rules_constants_recorded_for_traceability(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products())
    payload = score_run_semantic(run_dir, judge=make_judge(contents=[j1_judge_response()]))

    rules = payload["rules"]["judge"]
    assert rules["prompt_version"] == JUDGE_PROMPT_VERSION
    assert rules["think"] is False and rules["temperature"] == 0
    for verdict in ("命中", "部分", "错"):
        assert verdict in rules["verdicts"]
    assert "major" in rules["severities"] and "minor" in rules["severities"]
    assert "分母" in rules["hallucination"] or "非空" in rules["hallucination"]
    assert payload["rules"]["null_discipline"]  # null 纪律沿用 v1 的说明
    assert payload["judge_status"]["model"] == DEFAULT_JUDGE_MODEL
    assert payload["judge_status"]["prompt_version"] == JUDGE_PROMPT_VERSION


def test_written_reports_distinguish_evidence_from_adopted_verdicts(tmp_path):
    sample = make_product(
        "counts", draft={**NULL_DRAFT, "chief_complaint": value("甲"),
                         "auxiliary_examination": value("乙"), "allergy_history": value("丙")},
        gold_report={"主诉": "丁", "辅助检查": "暂无", "既往史": None},
    )
    run_dir = build_run_dir(tmp_path, [sample])
    judge = make_judge(judge_content([
        judge_item("chief_complaint", gold_entities=["丁"], model_entities=["甲"],
                   pairs=[("丁", "甲")]),
        judge_item("auxiliary_examination", "错"),
    ]))
    write_scores_v2(run_dir, score_run_semantic(run_dir, judge=judge))
    call, = judge.transport.calls
    prompt = call["messages"][1]["content"]
    assert [line for line in prompt.splitlines() if line.startswith("   初稿：")] == [
        "   初稿：甲", "   初稿：乙",
    ]
    payload = json.loads((run_dir / "scores-v2.json").read_text())
    allergy = field_of(payload, "counts", "allergy_history")
    assert (allergy["verdict"], allergy["judge"]) == ("不评", None)
    exam = field_of(payload, "counts", "auxiliary_examination")
    assert exam["judge"] and exam["verdict_source"] == "v1" and exam["verdict"] == "错"
    chief = field_of(payload, "counts", "chief_complaint")
    assert (chief["v1_verdict"], chief["verdict_source"], chief["verdict"]) == ("错", "judge", "命中")
    status = payload["judge_status"]
    summary = payload["summary"]
    assert summary["semantic"]["valid"] == 7
    assert summary["semantic"]["hit_partial_rate"] == round(6 / 7, 4)
    assert summary["hallucination"]["nonempty_entry_count"] == 3
    assert status["judge_evidence_field_count"] == 2
    assert status["judge_verdict_field_count"] == status["judged_field_count"] == 1
    md = (run_dir / "scores-v2.md").read_text()
    assert "准确率分母 7；模型非空字段数 3；有判定证据的字段数 2；采用判定档位的字段数 1" in md
    from evals.score_semantic import render_v2_markdown

    del status['judge_evidence_field_count'], status['judge_verdict_field_count']
    assert render_v2_markdown(payload) == md


def test_md_report_three_calibers_with_required_notes(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products())
    payload = score_run_semantic(run_dir, judge=make_judge(contents=[j1_judge_response()]))
    from evals.score_semantic import render_v2_markdown

    md = render_v2_markdown(payload)

    # 三类口径并列：语义 / 实体 / 字符
    assert "语义" in md and "实体" in md and "字符" in md
    assert "命中+部分" in md and "micro-F1" in md
    # 两条必备注：EMRModel 不可复现口径不作物标；null 预测为独立评分类别
    assert "EMRModel" in md and "88.1%" in md and "不可复现" in md
    assert "null 预测" in md and "独立评分类别" in md
    # 幻觉条目与严重度、人工改判列
    assert "幻觉" in md and "major" in md
    assert "人工改判" in md
    # 判定层状态可见
    assert "判定层" in md
    for line in md.splitlines():
        if line.startswith("|"):
            assert "\n" not in line and line.count("|") >= 3


# ---------- 切片 8：CLI ----------


def test_cli_writes_products_with_injected_default_judge(tmp_path, monkeypatch, capsys):
    run_dir = build_run_dir(tmp_path, v2_products())
    judge = make_judge(contents=[j1_judge_response()])
    monkeypatch.setattr("evals.score_semantic.build_default_judge",
                        lambda model, base_url, timeout_s: judge)

    semantic_main([str(run_dir)])

    assert (run_dir / "scores-v2.json").is_file()
    assert (run_dir / "scores-v2.md").is_file()
    out = capsys.readouterr().out
    assert "v2 评分完成" in out and "判定层" in out
    assert "幻觉率" in out and "micro-F1" in out and str(run_dir) in out
    payload = json.loads((run_dir / "scores-v2.json").read_text(encoding="utf-8"))
    assert payload["summary"]["semantic"]["counts"]["命中"] == 10


def test_cli_no_judge_flag_skips_layer_and_model_flag_is_passed(tmp_path, monkeypatch):
    run_dir = build_run_dir(tmp_path, v2_products())

    def fail_factory(model, base_url, timeout_s):
        raise AssertionError("--no-judge 时不得构建判定器")

    monkeypatch.setattr("evals.score_semantic.build_default_judge", fail_factory)
    semantic_main([str(run_dir), "--no-judge"])
    payload = json.loads((run_dir / "scores-v2.json").read_text(encoding="utf-8"))
    assert payload["judge_status"]["reason"] == "explicitly-skipped"

    captured = {}

    def capture_factory(model, base_url, timeout_s):
        captured.update(model=model, base_url=base_url)
        return make_judge(contents=[j1_judge_response()])

    monkeypatch.setattr("evals.score_semantic.build_default_judge", capture_factory)
    semantic_main([str(run_dir), "--refresh-judge", "--model", "qwen3:8b",
                   "--base-url", "http://ollama.test:11434"])
    assert captured["model"] == "qwen3:8b"


def test_cli_missing_run_json_exits_with_hint(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        semantic_main([str(tmp_path / "nope")])
    assert excinfo.value.code == 2


# ---------- 切片 9：judge-v2 判定器健壮性（互斥规则 / 矛盾处置链 / 样本级隔离 /
# ---------- 缓存版本隔离；#28/#29 A/B 暴露缺陷的回归） ----------


def contradictory_j1_response() -> str:
    """j1 的矛盾响应：diagnosis 混合接地（主体有依据+附加无依据）被误判为有依据。

    即 #28 在 imcs21-dev-0010、#29 在 0007 复现的确定性自相矛盾形态：
    transcript_grounded=true 且 fabrication_severity=minor。
    """
    fields = json.loads(j1_judge_response())["fields"]
    dx = next(f for f in fields if f["field_key"] == "diagnosis")
    dx["transcript_grounded"] = True
    dx["fabrication_severity"] = "minor"
    dx["rationale"] = "主体诊断有转写依据，附加诊断无依据"
    return judge_content(fields)


def test_judge_v2_rubric_states_grounded_severity_mutual_exclusion():
    """judge-v2：互斥规则进 rubric——全内容有依据才 true、混合内容判 false、
    severity 只评编造不评缺漏。"""
    from evals.score_semantic import _judge_system_prompt

    assert JUDGE_PROMPT_VERSION == "judge-v2"
    system = _judge_system_prompt()
    assert "当且仅当" in system
    assert "混合" in system
    assert "不评价信息缺漏" in system


def test_contradiction_triggers_corrected_retry_then_recovers(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products()[:1])
    judge = make_judge(
        contents=[contradictory_j1_response(), j1_judge_response()]
    )
    payload = score_run_semantic(run_dir, judge=judge)

    # 矛盾 → 同一样本附修正指令重判一次（temperature 0 的第二次调用）
    assert len(judge.transport.calls) == 2
    first_user = judge.transport.calls[0]["messages"][1]["content"]
    second_user = judge.transport.calls[1]["messages"][1]["content"]
    assert "修正" not in first_user
    assert "修正" in second_user
    assert "diagnosis" in second_user  # 矛盾说明（字段级）进修正指令
    assert "混合" in second_user       # 互斥规则复述进修正指令

    status = payload["judge_status"]
    assert status["available"] is True
    assert status["merged_sample_count"] == 0 and status["degraded_sample_count"] == 0
    # 干净重判结果被采纳（与无矛盾路径一致）
    dx = field_of(payload, "j1", "diagnosis")
    assert dx["judge"]["transcript_grounded"] is False
    assert payload["summary"]["hallucination"]["major_count"] == 1


def test_persistent_contradiction_merges_to_safe_direction(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products()[:1])
    judge = make_judge(
        contents=[contradictory_j1_response(), contradictory_j1_response()]
    )
    payload = score_run_semantic(run_dir, judge=judge)

    # 重判（带修正指令）后仍矛盾 → 安全方向确定性归并，不降级
    assert len(judge.transport.calls) == 2
    status = payload["judge_status"]
    assert status["available"] is True
    assert status["merged_sample_count"] == 1 and status["merged_samples"] == ["j1"]
    assert status["degraded_sample_count"] == 0
    j1 = next(s for s in payload["samples"] if s["sample_id"] == "j1")
    assert j1["judge_merged"] is True and j1["judge_degraded"] is None

    dx = field_of(payload, "j1", "diagnosis")
    assert dx["judge"]["transcript_grounded"] is False      # 归并方向：取 false
    assert dx["judge"]["fabrication_severity"] == "minor"   # severity 保留
    # 归并后计入编造（宁多报编造不漏报），severity 沿用判定层标注
    items = {
        (row["sample_id"], row["field_key"]): row
        for row in payload["summary"]["hallucination"]["items"]
    }
    assert items[("j1", "diagnosis")]["source"] == "judge-ungrounded"
    assert items[("j1", "diagnosis")]["severity"] == "minor"

    # 归并规则同源落盘（rules）与 md 报告注记
    assert "归并" in payload["rules"]["judge"]["contradiction_handling"]
    from evals.score_semantic import render_v2_markdown

    assert "归并" in render_v2_markdown(payload)

    # 归并结果入缓存：重跑零调用、载荷逐字节一致（含 merged 标记）
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    again = make_judge(contents=[])
    payload2 = score_run_semantic(run_dir, judge=again)
    assert again.transport.calls == []
    assert json.dumps(payload2, ensure_ascii=False, sort_keys=True) == canonical


def test_single_sample_failure_degrades_only_that_sample(tmp_path):
    j4 = make_product(
        "j4",
        draft={
            "chief_complaint": value("又吐又泻"),
            "present_illness": value("腹泻3天伴发热"),
            "diagnosis": value("小儿肺炎"),
            "physical_examination": value("体温37.8℃"),
            "past_history": None, "allergy_history": None,
            "auxiliary_examination": None, "treatment_plan": None,
        },
        gold_report={
            "主诉": "腹泻伴呕吐", "现病史": "腹泻三天，夜间加重，伴发热，精神可",
            "既往史": None, "辅助检查": "暂无", "诊断": "急性支气管炎", "建议": None,
        },
    )
    run_dir = build_run_dir(tmp_path, [j1 := v2_products()[0], j4])
    bad = "不是 JSON"  # 结构不合法：重试一次仍失败 → 样本级降级
    judge = make_judge(contents=[bad, bad, j1_judge_response()])
    payload = score_run_semantic(run_dir, judge=judge)

    # 单样本问题只降级该样本，绝不拖垮整批
    status = payload["judge_status"]
    assert status["available"] is True
    assert status["judged_sample_count"] == 1
    assert status["degraded_sample_count"] == 1
    assert set(status["degraded_samples"]) == {"j1"}
    j1s = next(s for s in payload["samples"] if s["sample_id"] == "j1")
    assert j1s["judge_degraded"] and "不是合法 JSON" in j1s["judge_degraded"]
    assert j1s["judge_merged"] is False
    cc1 = field_of(payload, "j1", "chief_complaint")
    assert cc1["verdict_source"] == "v1" and cc1["judge"] is None  # 档位沿 v1
    cc4 = field_of(payload, "j4", "chief_complaint")
    assert cc4["verdict_source"] == "judge" and cc4["verdict"] == "命中"
    # 实体口径仍可用（来自成功样本 j4）
    assert payload["summary"]["entity"] is not None

    # 失败样本不写缓存（可重试）：重跑只重调 j1，此后零降级
    retry = make_judge(contents=[j1_judge_response()])
    payload3 = score_run_semantic(run_dir, judge=retry)
    assert len(retry.transport.calls) == 1
    assert payload3["judge_status"]["degraded_sample_count"] == 0
    assert payload3["judge_status"]["judged_sample_count"] == 2


def test_unmergeable_contradiction_degrades_sample_not_batch(tmp_path):
    """grounded=false 且 severity=none 无安全归并方向：重判仍矛盾 → 样本级降级。"""
    fields = json.loads(j1_judge_response())["fields"]
    cc = next(f for f in fields if f["field_key"] == "chief_complaint")
    cc["transcript_grounded"] = False
    cc["fabrication_severity"] = "none"
    bad = judge_content(fields)
    run_dir = build_run_dir(tmp_path, v2_products()[:1])
    judge = make_judge(contents=[bad, bad])
    payload = score_run_semantic(run_dir, judge=judge)

    assert len(judge.transport.calls) == 2
    status = payload["judge_status"]
    # 唯一待判定样本失败 → 整批无判定层数据，available=false（与传输全失败同语义；
    # 多样本时的隔离语义见 test_single_sample_failure_degrades_only_that_sample）
    assert status["available"] is False
    assert status["degraded_sample_count"] == 1
    cc1 = field_of(payload, "j1", "chief_complaint")
    assert cc1["verdict_source"] == "v1" and cc1["judge"] is None


def test_cache_filename_single_sourced_from_prompt_version():
    """缓存文件名由 JUDGE_PROMPT_VERSION 派生（单一来源，版本不再写死进文件名第二处）；
    当前版本下与既有 run 目录的 judge-v2-cache.json 同名——旧缓存文件不失效。"""
    from evals.score_semantic import JUDGE_CACHE_FILENAME

    assert JUDGE_CACHE_FILENAME == f"{JUDGE_PROMPT_VERSION}-cache.json"
    assert JUDGE_CACHE_FILENAME == "judge-v2-cache.json"  # 向后兼容锚定（既有 run 目录）


def test_rerun_hits_existing_multiversion_cache_file_zero_calls(tmp_path):
    """既有 run 目录形态的 judge-v2-cache.json（judge-v1 分区残留 + judge-v2 分区）
    在文件名收敛为版本派生后仍被读取命中——零模型调用、旧分区保留。"""
    run_dir = build_run_dir(tmp_path, v2_products()[:1])
    prime = make_judge(contents=[j1_judge_response()])
    score_run_semantic(run_dir, judge=prime)
    cache = run_dir / "judge-v2-cache.json"
    data = json.loads(cache.read_text(encoding="utf-8"))
    data["judge-v1"] = {"j1": {"key": "legacy", "response": {}}}  # 旧版本分区残留形态
    dump(cache, data)

    again = make_judge(contents=[])
    score_run_semantic(run_dir, judge=again)
    assert again.transport.calls == []  # 命中既有缓存文件，零模型调用
    data2 = json.loads(cache.read_text(encoding="utf-8"))
    assert data2["judge-v1"]["j1"]["key"] == "legacy"  # 旧分区写回不动


def test_cache_version_isolation_preserves_old_version_entries(tmp_path):
    run_dir = build_run_dir(tmp_path, v2_products()[:1])
    cache = run_dir / "judge-v2-cache.json"
    # 旧单版本格式缓存（judge-v1 及以前）：即使伪造 key 也不得复用，且保留不删
    dump(cache, {
        "prompt_version": "judge-v1",
        "entries": {"j1": {"key": "legacy", "response": {"diagnosis": {}}}},
    })
    judge = make_judge(contents=[j1_judge_response()])
    payload = score_run_semantic(run_dir, judge=judge)

    assert len(judge.transport.calls) == 1  # 版本隔离：旧缓存不复用
    assert payload["judge_status"]["available"] is True
    data = json.loads(cache.read_text(encoding="utf-8"))
    assert data["judge-v1"]["j1"]["key"] == "legacy"   # 旧版本条目保留
    assert set(data[JUDGE_PROMPT_VERSION]) == {"j1"}   # 新条目按版本分区落盘

    # 重跑：命中 judge-v2 分区缓存，零调用
    again = make_judge(contents=[])
    score_run_semantic(run_dir, judge=again)
    assert again.transport.calls == []
    data2 = json.loads(cache.read_text(encoding="utf-8"))
    assert data2["judge-v1"]["j1"]["key"] == "legacy"  # 写回不动旧版本分区
