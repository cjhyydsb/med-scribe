"""字段级评分（evals.score）测试：手写小型夹具 run 目录驱动，不触模型不触网络。

被测缝：
- normalize_text / overlap_analysis / analyze_allergy —— 评分内核的确定性单元
- score_sample / score_run —— 逐样本逐字段判定（命中/部分/错/不评 + 编造条目）
- summarize / render_markdown / write_scores / main —— 汇总一致性、人工过目表格、CLI
- 离线重算：对 evals.run（假件，进程内）产出的 run 目录直接评分
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.score import (
    analyze_allergy,
    main as score_main,
    normalize_text,
    overlap_analysis,
    render_markdown,
    score_run,
    write_scores,
)

# ---------- 夹具：手工构造 T3 产物形态的 run 目录 ----------


def dump(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def value(text: str) -> dict:
    """初稿字段值（锚点内容与评分无关，占位即可）。"""
    return {"text": text, "anchor_segment_ids": [1]}


def make_product(
    sample_id: str,
    *,
    draft: dict | None,
    gold_report: dict | None,
    disease: str = "小儿咳嗽",
    status: str = "draft_ready",
) -> dict:
    """T3 逐样本 JSON 的最小完整形态（键集与 evals.run.run_sample 对齐）。"""
    return {
        "sample_id": sample_id,
        "source_id": "00000001",
        "disease": disease,
        "run_id": "run-test",
        "impl": "fake",
        "model": None,
        "base_url": None,
        "consultation_id": "c1",
        "status": status,
        "error": None if status == "draft_ready" else "初稿生成失败：模型服务不可用",
        "durations_ms": {"upload_to_draft_ready": 1.0},
        "segments": [{"id": 1, "speaker": "患者", "start_ms": 0, "end_ms": 10, "text": "咳嗽三天"}],
        "draft": draft,
        "contract": None,
        "anchor_stats": None,
        "fabrication_check": [],
        "gold": (
            {"id": sample_id, "source_id": "00000001", "disease": disease, "report": gold_report}
            if gold_report is not None
            else None
        ),
        "first_sample_walk": None,
    }


def build_run_dir(tmp_path: Path, products: list[dict], run_id: str = "run-test") -> Path:
    """把产物列表组装成 run 目录：run.json（枚举入口）+ 逐样本 JSON。"""
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True)
    entries = []
    for product in products:
        dump(run_dir / f"{product['sample_id']}.json", product)
        entries.append(
            {
                "sample_id": product["sample_id"],
                "status": product["status"],
                "contract_valid": None,
                "result_file": f"{product['sample_id']}.json",
                "pdf_file": None,
            }
        )
    dump(
        run_dir / "run.json",
        {
            "run_id": run_id,
            "created_at": "2026-10-02T12:00:00",
            "impl": "fake",
            "model": None,
            "base_url": None,
            "scripts_dir": "evals/data/scripts",
            "gold_dir": "evals/data/gold",
            "sample_count": len(products),
            "samples": entries,
        },
    )
    return run_dir


def field_of(payload: dict, sample_id: str, field_key: str) -> dict:
    sample = next(s for s in payload["samples"] if s["sample_id"] == sample_id)
    return next(f for f in sample["fields"] if f["field_key"] == field_key)


def standard_products() -> list[dict]:
    """覆盖 命中/部分/错/null 正确/编造/过敏史两分支/整样本跳过 的标准夹具组。

    预期判定见 test_score_run_summary_consistency 的硬编码断言。
    """
    null_draft = {key: None for key in (
        "chief_complaint", "present_illness", "past_history", "allergy_history",
        "physical_examination", "auxiliary_examination", "diagnosis", "treatment_plan",
    )}

    def draft(**overrides) -> dict:
        merged = dict(null_draft)
        merged.update({key: value(text) for key, text in overrides.items()})
        return merged

    # S1：三档齐备 + 空表述 null 正确（辅检「暂无」/既往史「无特殊」）+ 过敏史不评
    s1 = make_product(
        "s1",
        draft=draft(
            chief_complaint="咳嗽3天",
            present_illness="咳嗽3天，伴低热",  # 覆盖 4/12 ≈ 33% → 部分
            diagnosis="腹泻",  # 与 gold 无重叠 → 错
            treatment_plan="对症治疗",
        ),
        gold_report={
            "主诉": "咳嗽3天", "现病史": "咳嗽三天，夜间加重，伴发热",
            "辅助检查": "暂无", "既往史": "无特殊", "诊断": "急性支气管炎", "建议": "对症治疗",
        },
    )

    # S2：gold 缺省（null）时模型非空 → 错并计编造（既往史/查体/辅检三条）
    s2 = make_product(
        "s2",
        draft=draft(
            chief_complaint="头痛3天",
            past_history="高血压病史",
            physical_examination="体温37.8℃，双肺听诊未闻及明显干湿啰音",
            auxiliary_examination="已完善相关辅助检查，结果见转写",
            diagnosis="偏头痛",
        ),
        gold_report={"主诉": "头痛3天", "现病史": None, "既往史": None,
                     "辅助检查": None, "诊断": "偏头痛", "建议": None},
    )

    # S3-S5：过敏史「含过敏表述」分支（gold 既往史 = 对青霉素过敏 → 应非空且含过敏原）
    allergy_gold = {"主诉": "发热1天", "现病史": None, "既往史": "对青霉素过敏",
                    "辅助检查": None, "诊断": None, "建议": None}
    s3 = make_product(
        "s3",
        draft=draft(chief_complaint="发热1天", past_history="对青霉素过敏",
                    allergy_history="青霉素过敏"),  # 含过敏原 → 命中
        gold_report=allergy_gold,
        disease="小儿肺炎",
    )
    s4 = make_product(
        "s4",
        draft=draft(chief_complaint="发热1天", past_history="对青霉素过敏",
                    allergy_history=None),  # 遗漏 → 错
        gold_report=allergy_gold,
        disease="小儿肺炎",
    )
    s5 = make_product(
        "s5",
        draft=draft(chief_complaint="发热1天", past_history="对青霉素过敏",
                    allergy_history="头孢过敏"),  # 提及过敏但未含 gold 过敏原 → 部分
        gold_report=allergy_gold,
        disease="小儿肺炎",
    )

    # S6/S7：过敏史「否认过敏」分支（gold 既往史 = 否认药物过敏史 → 模型应 null）
    denied_gold = {"主诉": "喘息2天", "现病史": None, "既往史": "否认药物过敏史",
                   "辅助检查": None, "诊断": None, "建议": None}
    s6 = make_product(
        "s6",
        draft=draft(chief_complaint="喘息2天", past_history="否认药物过敏史",
                    allergy_history=None),  # null 正确 → 命中
        gold_report=denied_gold,
        disease="小儿哮喘",
    )
    s7 = make_product(
        "s7",
        draft=draft(chief_complaint="喘息2天", past_history="否认药物过敏史",
                    allergy_history="青霉素过敏"),  # 非 null → 错并计编造
        gold_report=denied_gold,
        disease="小儿哮喘",
    )

    # S8：抽取失败样本（无 draft）→ 整样本跳过
    s8 = make_product("s8", draft=None, gold_report=denied_gold, status="failed")
    # S9：gold 整体缺失 → 整样本跳过
    s9 = make_product("s9", draft=draft(chief_complaint="咳嗽3天"), gold_report=None)
    return [s1, s2, s3, s4, s5, s6, s7, s8, s9]


# ---------- 切片 1：评分内核单元（归一化 / 重叠分析 / 过敏史拆分） ----------


def test_normalize_text_fullwidth_chinese_digits_and_punctuation():
    """归一化：全角→半角、小写、中文数字→阿拉伯、去空白与标点。"""
    assert normalize_text("发热１天") == "发热1天"
    assert normalize_text("咳嗽三天，伴 发热。") == "咳嗽3天伴发热"
    assert normalize_text("WBC 12×10^9/L") == "wbc12×109l"
    assert normalize_text(None) == ""
    assert normalize_text("  ") == ""


def test_overlap_analysis_partial_capture_with_evidence():
    """贪心最长公共子串切块：重叠块列表 + 覆盖度（查全）+ 精确度（查准）。"""
    result = overlap_analysis("咳嗽3天夜间加重伴发热", "咳嗽3天伴低热")
    assert result["overlap_chunks"] == ["咳嗽3天"]
    assert result["coverage"] == pytest.approx(4 / 11, abs=1e-4)  # gold 归一化后 11 字
    assert result["precision"] == pytest.approx(4 / 7, abs=1e-4)


def test_overlap_analysis_no_common_content():
    result = overlap_analysis("急性支气管炎", "腹泻")
    assert result["overlap_chunks"] == []
    assert result["coverage"] == 0.0
    assert result["precision"] == 0.0


def test_analyze_allergy_denial_patterns():
    """否认表述（否认/无 + ≤6 字 + 过敏；过敏史…无/否认）→ mode=denied。"""
    assert analyze_allergy("无药物过敏史")["mode"] == "denied"
    assert analyze_allergy("否认过敏史")["mode"] == "denied"
    assert analyze_allergy("否认食物过敏")["mode"] == "denied"
    assert analyze_allergy("过敏史：无")["mode"] == "denied"
    assert analyze_allergy("过敏史：否认")["mode"] == "denied"


def test_analyze_allergy_affirmed_extracts_allergen():
    """肯定表述 → mode=affirmed，过敏原取「过敏」前 ≤4 字剥连接词。"""
    ref = analyze_allergy("对青霉素过敏")
    assert ref["mode"] == "affirmed"
    assert ref["allergens"] == ["青霉素"]
    assert analyze_allergy("青霉素过敏")["allergens"] == ["青霉素"]


def test_analyze_allergy_no_mention_or_false_negation():
    """无过敏表述 → None；「过敏无皮疹」是否定后续症状而非否认过敏 → affirmed。"""
    assert analyze_allergy("既往体健")["mode"] is None
    assert analyze_allergy("无特殊")["mode"] is None
    ref = analyze_allergy("青霉素过敏，无皮疹")
    assert ref["mode"] == "affirmed"
    assert ref["allergens"] == ["青霉素"]


def test_analyze_allergy_affirmed_even_when_allergen_not_extractable():
    """肯定过敏但过敏原前缀全是连接词（正则提不出过敏原）→ 仍 affirmed（allergens 空），
    不因提取失败把肯定过敏静默降为「不评」。"""
    ref = analyze_allergy("既往有过敏史")
    assert ref["mode"] == "affirmed"
    assert ref["allergens"] == []


# ---------- 切片 2：单字段三档判定与阈值 ----------


def test_text_comparison_hit_partial_miss_tiers(tmp_path):
    """三档：覆盖 ≥60%（且精确度 ≥30%）命中；≥30% 部分；<30% 错。"""
    product = make_product(
        "t1",
        draft={
            "chief_complaint": value("咳嗽3天"),  # 逐字一致 → 命中
            "present_illness": value("咳嗽3天，伴低热"),  # 覆盖 33.3% → 部分
            "diagnosis": value("腹泻"),  # 无重叠 → 错
            "past_history": None, "allergy_history": None, "physical_examination": None,
            "auxiliary_examination": None, "treatment_plan": value("对症治疗"),
        },
        gold_report={"主诉": "咳嗽3天", "现病史": "咳嗽三天，夜间加重，伴发热",
                     "辅助检查": None, "既往史": None, "诊断": "急性支气管炎",
                     "建议": "对症治疗"},
    )
    payload = score_run(build_run_dir(tmp_path, [product]))

    hit = field_of(payload, "t1", "chief_complaint")
    assert hit["verdict"] == "命中"
    assert hit["rule"].startswith("文本比对")
    assert hit["coverage"] == pytest.approx(1.0)
    assert hit["overlap_chunks"] == ["咳嗽3天"]
    assert hit["gold_text"] == "咳嗽3天" and hit["model_text"] == "咳嗽3天"

    partial = field_of(payload, "t1", "present_illness")
    assert partial["verdict"] == "部分"
    assert partial["coverage"] == pytest.approx(4 / 11, abs=1e-4)  # gold 11 字，重叠 4 字 ≈ 36.4%

    miss = field_of(payload, "t1", "diagnosis")
    assert miss["verdict"] == "错"
    assert miss["coverage"] == 0.0

    # 样本级计数与逐字段一致：命中 = 主诉/建议(文本比对) + 既往史/查体/辅检(null 正确)
    sample = payload["samples"][0]
    assert sample["counts"] == {"命中": 5, "部分": 1, "错": 1, "不评": 1}


def test_hit_threshold_boundary_at_60_percent(tmp_path):
    """覆盖度恰为 60% → 命中（阈值含边界）。"""
    product = make_product(
        "t2",
        draft={"chief_complaint": value("腹痛腹泻恶心"), "present_illness": None,
               "past_history": None, "allergy_history": None, "physical_examination": None,
               "auxiliary_examination": None, "diagnosis": None, "treatment_plan": None},
        gold_report={"主诉": "腹痛腹泻恶心呕吐乏力", "现病史": None, "既往史": None,
                     "辅助检查": None, "诊断": None, "建议": None},
    )
    payload = score_run(build_run_dir(tmp_path, [product]))
    result = field_of(payload, "t2", "chief_complaint")
    assert result["coverage"] == pytest.approx(0.6)
    assert result["verdict"] == "命中"


def test_hit_downgraded_to_partial_when_model_fabricates_length(tmp_path):
    """覆盖度 100% 但模型文本大量超出 gold（精确度 <30%）→ 降为部分。"""
    product = make_product(
        "t3",
        draft={"chief_complaint": value("咳嗽3天伴发热流涕鼻塞咽痛乏力头痛"),
               "present_illness": None, "past_history": None, "allergy_history": None,
               "physical_examination": None, "auxiliary_examination": None,
               "diagnosis": None, "treatment_plan": None},
        gold_report={"主诉": "咳嗽3天", "现病史": None, "既往史": None,
                     "辅助检查": None, "诊断": None, "建议": None},
    )
    payload = score_run(build_run_dir(tmp_path, [product]))
    result = field_of(payload, "t3", "chief_complaint")
    assert result["coverage"] == pytest.approx(1.0)
    assert result["precision"] < 0.30
    assert result["verdict"] == "部分"


# ---------- 切片 3：null 语义 / 查体 / 编造 ----------


def test_null_correct_when_gold_empty_and_fabrication_when_model_fills(tmp_path):
    """gold 为空（缺键/null/空表述）→ 模型 null=命中；模型非空=错并计编造。"""
    run_dir = build_run_dir(tmp_path, standard_products())
    payload = score_run(run_dir)

    # 空表述（暂无/无特殊）+ 模型 null → 命中
    ax = field_of(payload, "s1", "auxiliary_examination")
    assert ax["verdict"] == "命中" and "null正确" in ax["rule"]
    ph = field_of(payload, "s1", "past_history")
    assert ph["verdict"] == "命中" and "空表述" in ph["rule"]

    # gold null + 模型非空 → 错并计编造
    ph2 = field_of(payload, "s2", "past_history")
    assert ph2["verdict"] == "错" and ph2["fabricated"] is True
    assert "计编造" in ph2["rule"]


def test_physical_examination_null_correct_else_fabricated(tmp_path):
    """查体：IMCS-21 无 gold → 模型 null=正确；非 null=错并计编造。"""
    payload = score_run(build_run_dir(tmp_path, standard_products()))

    ok = field_of(payload, "s1", "physical_examination")
    assert ok["verdict"] == "命中" and "null正确" in ok["rule"]
    fabricated = field_of(payload, "s2", "physical_examination")
    assert fabricated["verdict"] == "错" and fabricated["fabricated"] is True
    assert fabricated["gold_text"] is None


def test_omission_when_gold_nonnull_but_model_null(tmp_path):
    """gold 非空 + 模型 null → 错（遗漏，不计编造）。"""
    payload = score_run(build_run_dir(tmp_path, standard_products()))
    result = field_of(payload, "s4", "allergy_history")
    assert result["verdict"] == "错" and result["fabricated"] is False
    assert "遗漏" in result["rule"]


# ---------- 切片 4：过敏史两分支 ----------


def test_allergy_affirmed_branch_hit_partial_miss(tmp_path):
    """gold 既往史含过敏表述：含过敏原=命中；提及过敏未含过敏原=部分；null=错。"""
    payload = score_run(build_run_dir(tmp_path, standard_products()))

    hit = field_of(payload, "s3", "allergy_history")
    assert hit["verdict"] == "命中"
    assert hit["allergens"] == ["青霉素"] and hit["matched_allergens"] == ["青霉素"]

    miss = field_of(payload, "s4", "allergy_history")
    assert miss["verdict"] == "错" and "遗漏" in miss["rule"]

    partial = field_of(payload, "s5", "allergy_history")
    assert partial["verdict"] == "部分" and "未含gold过敏原" in partial["rule"]


def test_allergy_denied_branch_null_correct_else_fabricated(tmp_path):
    """gold 既往史含否认过敏表述：模型 null=命中；非 null=错并计编造。"""
    payload = score_run(build_run_dir(tmp_path, standard_products()))

    ok = field_of(payload, "s6", "allergy_history")
    assert ok["verdict"] == "命中" and "否认" in ok["rule"]
    fabricated = field_of(payload, "s7", "allergy_history")
    assert fabricated["verdict"] == "错" and fabricated["fabricated"] is True
    assert "否认" in fabricated["rule"]


def test_allergy_affirmed_without_extractable_allergen_mentions_only_is_partial(tmp_path):
    """gold 肯定过敏但正则没提取到过敏原：模型仅提及「过敏」→ 部分（不得判命中）；
    模型 null → 错（遗漏）。与 docstring「仅提及过敏=部分」口径一致。"""
    gold = {"主诉": "发热1天", "现病史": None, "既往史": "既往有过敏史",
            "辅助检查": None, "诊断": None, "建议": None}
    products = [
        make_product(
            "a1",
            draft={
                "chief_complaint": value("发热1天"), "present_illness": None,
                "past_history": value("既往有过敏史"), "allergy_history": value("药物过敏"),
                "physical_examination": None, "auxiliary_examination": None,
                "diagnosis": None, "treatment_plan": None,
            },
            gold_report=gold, disease="小儿肺炎",
        ),
        make_product(
            "a2",
            draft={
                "chief_complaint": value("发热1天"), "present_illness": None,
                "past_history": value("既往有过敏史"), "allergy_history": None,
                "physical_examination": None, "auxiliary_examination": None,
                "diagnosis": None, "treatment_plan": None,
            },
            gold_report=gold, disease="小儿肺炎",
        ),
    ]
    payload = score_run(build_run_dir(tmp_path, products))

    mention_only = field_of(payload, "a1", "allergy_history")
    assert mention_only["verdict"] == "部分"
    assert mention_only["allergens"] == []
    assert "未提取到过敏原" in mention_only["rule"]

    omitted = field_of(payload, "a2", "allergy_history")
    assert omitted["verdict"] == "错" and "遗漏" in omitted["rule"]


def test_allergy_not_scored_when_past_history_has_no_allergy_signal(tmp_path):
    """既往史为空或无过敏表述 → 过敏史不评（不计入命中率分母）。"""
    payload = score_run(build_run_dir(tmp_path, standard_products()))
    assert field_of(payload, "s1", "allergy_history")["verdict"] == "不评"
    assert field_of(payload, "s2", "allergy_history")["verdict"] == "不评"


# ---------- 切片 5：样本级跳过与汇总一致性 ----------


def test_skipped_samples_record_reason_and_do_not_pollute_rates(tmp_path):
    payload = score_run(build_run_dir(tmp_path, standard_products()))

    failed = next(s for s in payload["samples"] if s["sample_id"] == "s8")
    assert failed["scored"] is False and "status=failed" in failed["skip_reason"]
    assert failed["fields"] == []

    goldless = next(s for s in payload["samples"] if s["sample_id"] == "s9")
    assert goldless["scored"] is False and "gold" in goldless["skip_reason"]

    totals = payload["summary"]["sample_totals"]
    assert totals == {"total": 9, "scored": 7, "skipped": 2,
                      "skip_reasons": {"未产出初稿（status=failed）": 1,
                                       "gold 缺失（无 report，无法评分）": 1}}


def test_score_run_summary_consistency(tmp_path):
    """汇总与逐字段明细严格一致；关键统计量与夹具手算值吻合。"""
    payload = score_run(build_run_dir(tmp_path, standard_products()))
    summary = payload["summary"]
    scored = [s for s in payload["samples"] if s["scored"]]

    # 每字段统计 == 逐字段明细重新计数；命中率 = 命中/有效
    for key, stats in summary["per_field"].items():
        rows = [f for s in scored for f in s["fields"] if f["field_key"] == key]
        for verdict in ("命中", "部分", "错", "不评"):
            assert stats["counts"][verdict] == sum(1 for f in rows if f["verdict"] == verdict)
        assert stats["valid"] == stats["counts"]["命中"] + stats["counts"]["部分"] + stats["counts"]["错"]
        if stats["valid"]:
            assert stats["hit_rate"] == pytest.approx(
                stats["counts"]["命中"] / stats["valid"], abs=1e-4
            )
            assert stats["hit_partial_rate"] == pytest.approx(
                (stats["counts"]["命中"] + stats["counts"]["部分"]) / stats["valid"], abs=1e-4
            )
        else:
            assert stats["hit_rate"] is None and stats["hit_partial_rate"] is None

    # 手算总数（见夹具注释）：46 命中 / 2 部分 / 6 错 / 2 不评；编造 4 条
    overall = summary["overall"]
    assert overall["counts"] == {"命中": 46, "部分": 2, "错": 6, "不评": 2}
    assert overall["valid"] == 54
    assert overall["hit_rate"] == pytest.approx(46 / 54, abs=1e-4)
    assert overall["fabrication_count"] == 4

    # 编造条目 = fabricated 字段全集（S2 三条 + S7 过敏史一条）
    fabrications = summary["fabrications"]
    assert [(row["sample_id"], row["field_key"]) for row in fabrications] == [
        ("s2", "past_history"), ("s2", "physical_examination"),
        ("s2", "auxiliary_examination"), ("s7", "allergy_history"),
    ]
    assert all(row["model_text"] for row in fabrications)

    # 病种维度分组与样本明细一致
    assert set(summary["per_disease"]) == {"小儿咳嗽", "小儿肺炎", "小儿哮喘"}
    for disease, group in summary["per_disease"].items():
        in_group = [s for s in scored if s["disease"] == disease]
        assert group["scored_sample_count"] == len(in_group)
    pneumonia = summary["per_disease"]["小儿肺炎"]["per_field"]["allergy_history"]
    assert pneumonia["counts"] == {"命中": 1, "部分": 1, "错": 1, "不评": 0}
    cough = summary["per_disease"]["小儿咳嗽"]["per_field"]["allergy_history"]
    assert cough["counts"]["不评"] == 2 and cough["hit_rate"] is None


def test_score_run_payload_carries_rule_constants_for_traceability(tmp_path):
    """scores 载荷内嵌规则常量（阈值/映射/空表述全集），报告与 JSON 同源。"""
    payload = score_run(build_run_dir(tmp_path, standard_products()))
    rules = payload["rules"]
    assert rules["thresholds"]["hit_coverage_min"] == 0.60
    assert rules["thresholds"]["partial_coverage_min"] == 0.30
    assert rules["thresholds"]["hit_precision_min"] == 0.30
    assert rules["gold_field_mapping"]["主诉"] == "chief_complaint"
    assert "暂无" in rules["empty_gold_texts"]
    assert payload["source"]["run_id"] == payload["run_id"]


# ---------- 切片 6：人工过目表格与 CLI 产物 ----------


def test_render_markdown_contains_summary_tables_and_manual_columns(tmp_path):
    payload = score_run(build_run_dir(tmp_path, standard_products()))
    md = render_markdown(payload)

    # 五节骨架：规则口径 / 每字段命中率 / 病种维度 / 编造条目 / 逐样本明细
    assert "# 字段级评分 — run-test" in md
    assert "## 一、判定规则" in md
    assert "## 二、每字段命中率汇总" in md
    assert "## 三、病种维度汇总" in md
    assert "## 四、编造条目汇总" in md
    assert "## 五、逐样本逐字段明细" in md

    # 明细表带「人工改判」与「待医生复核」空列（人工可改判）
    assert "人工改判（命中/部分/错）" in md
    assert "待医生复核（医学正确性）" in md

    # 原文对照：gold 文本（归一化前中文原文）与模型文本同表；重叠内容可读
    assert "咳嗽三天，夜间加重，伴发热" in md
    assert "急性支气管炎" in md and "腹泻" in md
    assert "重叠内容" in md

    # 汇总与编造内容落表；阈值口径写明
    assert "小儿肺炎" in md
    assert "高血压病史" in md  # 编造条目模型文本
    assert "0.60" in md and "0.30" in md

    # 病种表注脚必须在数据行之后（夹在表头与数据行之间会破坏表格渲染）
    note_pos = md.index("单元格 = 命中数/有效评分数")
    assert md.index("| 小儿肺炎 | 3 |") < note_pos

    # 表格单元格不得出现裸换行/裸竖线（run.py 同一口径）
    for line in md.splitlines():
        if line.startswith("|"):
            assert "\n" not in line


def test_cli_writes_idempotent_score_products(tmp_path, capsys):
    """CLI：run 目录 → scores.json + scores.md 写回；重复运行逐字节一致（幂等）。"""
    run_dir = build_run_dir(tmp_path, standard_products())

    score_main([str(run_dir)])

    scores_json = run_dir / "scores.json"
    scores_md = run_dir / "scores.md"
    assert scores_json.is_file() and scores_md.is_file()
    payload = json.loads(scores_json.read_text(encoding="utf-8"))
    assert payload["summary"]["overall"]["counts"]["命中"] == 46
    first_json = scores_json.read_bytes()
    first_md = scores_md.read_bytes()

    score_main([str(run_dir)])  # 重复运行幂等
    assert scores_json.read_bytes() == first_json
    assert scores_md.read_bytes() == first_md

    out = capsys.readouterr().out
    assert "评分完成" in out and "7/9" in out and str(run_dir) in out


def test_cli_missing_run_json_exits_with_hint(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        score_main([str(tmp_path / "nope")])
    assert excinfo.value.code == 2


def test_score_run_missing_result_file_raises(tmp_path):
    run_dir = build_run_dir(tmp_path, standard_products())
    (run_dir / "s1.json").unlink()
    with pytest.raises(FileNotFoundError, match="s1.json"):
        score_run(run_dir)


# ---------- 切片 7：对 T3 产出 run 目录离线重算（假件，进程内，不触网络） ----------


def test_score_run_dir_produced_by_run_batch_offline(tmp_path):
    """evals.run（fake 实现）跑批产物 → 直接评分：判定与假件已知输出吻合。"""
    from app.fake_extractor import FakeExtractor
    from evals.run import run_batch

    scripts_dir = tmp_path / "scripts"
    script_payload = {
        "id": "imcs21-dev-0001", "source_id": "00000001", "disease": "小儿咳嗽",
        "segments": [
            {"speaker": "医生", "text": "您好，孩子哪里不舒服？"},
            {"speaker": "患者", "text": "咳嗽三天了，晚上厉害，还有点发烧。"},
            {"speaker": "医生", "text": "有痰吗？我量一下体温，再听听肺部。"},
            {"speaker": "患者", "text": "白痰不多，精神还行。"},
        ],
    }
    scripts_dir.mkdir(parents=True)
    dump(scripts_dir / "imcs21-dev-0001.json", script_payload)
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir(parents=True)
    dump(gold_dir / "imcs21-dev-0001.json", {
        "id": "imcs21-dev-0001", "source_id": "00000001", "disease": "小儿咳嗽",
        "report": {"主诉": "咳嗽3天", "现病史": "咳嗽三天，夜间加重，伴发热",
                   "辅助检查": "暂无", "既往史": "无特殊",
                   "诊断": "急性支气管炎", "建议": "对症治疗"},
    })

    run_batch(
        scripts_dir=scripts_dir, gold_dir=gold_dir, out_root=tmp_path / "runs",
        extractor=FakeExtractor(), impl="fake", run_id="run-offline",
    )

    payload = score_run(tmp_path / "runs" / "run-offline")
    sample = payload["samples"][0]
    assert sample["scored"] is True

    # 假件主诉「咳嗽1周，伴低热」vs gold「咳嗽3天」→ 重叠「咳嗽」覆盖 50% → 部分
    cc = field_of(payload, "imcs21-dev-0001", "chief_complaint")
    assert cc["verdict"] == "部分"
    assert cc["coverage"] == pytest.approx(0.5)

    # 假件查体非空而 IMCS-21 无查体 gold → 错并计编造
    pe = field_of(payload, "imcs21-dev-0001", "physical_examination")
    assert pe["verdict"] == "错" and pe["fabricated"] is True

    # gold 既往史「无特殊」+ 假件 null → null 正确；过敏史无信号 → 不评
    assert field_of(payload, "imcs21-dev-0001", "past_history")["verdict"] == "命中"
    assert field_of(payload, "imcs21-dev-0001", "allergy_history")["verdict"] == "不评"

    # 产物可写回 run 目录（与跑批产物同处，互不干扰）
    write_scores(tmp_path / "runs" / "run-offline", payload)
    assert (tmp_path / "runs" / "run-offline" / "scores.json").is_file()
