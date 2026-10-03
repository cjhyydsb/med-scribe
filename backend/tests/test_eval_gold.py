"""金标（Gold）语义内核（evals.gold）测试：null 纪律一次编码后的单一来源（票 #36）。

被测缝（内核公共 interface，#39 pass engine / #40 渲染层后续在此之上构建）：
- 金标键映射 GOLD_KEY_TO_FIELD / FIELD_TO_GOLD_KEY（六字段，查体/过敏史不在其中）
- 空金标口径 gold_state / gold_is_empty（缺键/null、空白/空表述、非空三态）
- 文本归一化 normalize_text（自 evals.score 原样迁入，行为不变）
- 过敏史拆分 analyze_allergy / allergy_reference（四态参照，null 纪律一次编码）
- 聚合骨架 empty_verdict_counts / field_stats / per_field_stats /
  tally_skip_reasons / sample_totals / overall_stats（skip 原因/样本小计/
  字段统计三段，两口径共用）
- 单一来源守卫：三个消费方（score / score_semantic / fewshot）的金标件与
  evals.score 的历史导出名都指向内核同一对象；内核不反向依赖任何消费方
"""

from __future__ import annotations

from pathlib import Path

import evals.fewshot
import evals.gold as gold
import evals.score
import evals.score_semantic
from app.extraction import DRAFT_FIELD_KEYS
from evals.gold import (
    ALLERGY_AFFIRMED,
    ALLERGY_DENIED,
    ALLERGY_EMPTY_PAST,
    ALLERGY_NO_MENTION,
    EMPTY_GOLD_TEXTS,
    GOLD_EMPTY_TEXT,
    GOLD_KEY_TO_FIELD,
    GOLD_MISSING,
    GOLD_NONEMPTY,
    VERDICT_HIT,
    VERDICT_MISS,
    VERDICT_PARTIAL,
    VERDICT_SKIP,
    VERDICTS,
    allergy_reference,
    empty_verdict_counts,
    field_stats,
    gold_is_empty,
    gold_state,
    normalize_text,
    overall_stats,
    per_field_stats,
    sample_totals,
    tally_skip_reasons,
)

# ---------- 切片 1：金标键映射 ----------


def test_gold_key_mapping_covers_six_fields_excluding_special_rules():
    """六字段映射：查体（gold 无此字段）与过敏史（既往史拆分）不在其中。"""
    assert set(GOLD_KEY_TO_FIELD) == {"主诉", "现病史", "既往史", "辅助检查", "诊断", "建议"}
    assert set(GOLD_KEY_TO_FIELD.values()) <= set(DRAFT_FIELD_KEYS)
    assert "physical_examination" not in GOLD_KEY_TO_FIELD.values()
    assert "allergy_history" not in GOLD_KEY_TO_FIELD.values()
    assert gold.FIELD_TO_GOLD_KEY == {v: k for k, v in GOLD_KEY_TO_FIELD.items()}


# ---------- 切片 2：空金标口径（三态） ----------


def test_gold_state_distinguishes_missing_empty_text_and_nonempty():
    assert gold_state(None) == GOLD_MISSING
    assert gold_state("") == GOLD_EMPTY_TEXT
    assert gold_state("  ") == GOLD_EMPTY_TEXT  # 空白归一化后为空串
    assert gold_state("无") == GOLD_EMPTY_TEXT  # 空表述
    assert gold_state("暂无") == GOLD_EMPTY_TEXT
    assert gold_state("咳嗽3天") == GOLD_NONEMPTY


def test_gold_is_empty_covers_full_null_discipline():
    """gold 为空（缺键/null/空白/空表述全集）→ 期望模型 null（对话未提及）。"""
    assert gold_is_empty(None) is True
    for text in EMPTY_GOLD_TEXTS:
        assert gold_is_empty(text) is True, text
    assert gold_is_empty("  ") is True
    assert gold_is_empty("咳嗽3天") is False
    assert gold_is_empty("无特殊") is True


# ---------- 切片 3：文本归一化（自 evals.score 原样迁入） ----------


def test_normalize_text_fullwidth_chinese_digits_and_punctuation():
    """归一化：全角→半角、小写、中文数字→阿拉伯、去空白与标点。"""
    assert normalize_text("发热１天") == "发热1天"
    assert normalize_text("咳嗽三天，伴 发热。") == "咳嗽3天伴发热"
    assert normalize_text("WBC 12×10^9/L") == "wbc12×109l"
    assert normalize_text(None) == ""
    assert normalize_text("  ") == ""


# ---------- 切片 4：过敏史拆分（analyze_allergy 原样迁入 + 参照四态） ----------


def test_analyze_allergy_denial_patterns():
    """否认表述（否认/无 + ≤6 字 + 过敏；过敏史…无/否认）→ mode=denied。"""
    assert gold.analyze_allergy("无药物过敏史")["mode"] == "denied"
    assert gold.analyze_allergy("否认过敏史")["mode"] == "denied"
    assert gold.analyze_allergy("否认食物过敏")["mode"] == "denied"
    assert gold.analyze_allergy("过敏史：无")["mode"] == "denied"
    assert gold.analyze_allergy("过敏史：否认")["mode"] == "denied"


def test_analyze_allergy_affirmed_extracts_allergen():
    """肯定表述 → mode=affirmed，过敏原取「过敏」前 ≤4 字剥连接词。"""
    ref = gold.analyze_allergy("对青霉素过敏")
    assert ref["mode"] == "affirmed"
    assert ref["allergens"] == ["青霉素"]
    assert gold.analyze_allergy("青霉素过敏")["allergens"] == ["青霉素"]


def test_analyze_allergy_no_mention_or_false_negation():
    """无过敏表述 → None；「过敏无皮疹」是否定后续症状而非否认过敏 → affirmed。"""
    assert gold.analyze_allergy("既往体健")["mode"] is None
    assert gold.analyze_allergy("无特殊")["mode"] is None
    ref = gold.analyze_allergy("青霉素过敏，无皮疹")
    assert ref["mode"] == "affirmed"
    assert ref["allergens"] == ["青霉素"]


def test_analyze_allergy_affirmed_even_when_allergen_not_extractable():
    """肯定过敏但过敏原前缀全是连接词（正则提不出过敏原）→ 仍 affirmed（allergens 空），
    不因提取失败把肯定过敏静默降为「不评」。"""
    ref = gold.analyze_allergy("既往有过敏史")
    assert ref["mode"] == "affirmed"
    assert ref["allergens"] == []


def test_allergy_reference_states_cover_null_discipline_branches():
    """过敏史参照四态：既往史为空/无过敏表述（无参照）→ 否认（应 null）→ 肯定（应含过敏原）。

    三个消费方的过敏史分支全部经此判定，不再各自编码 null 纪律。
    """
    assert allergy_reference(None)["state"] == ALLERGY_EMPTY_PAST
    assert allergy_reference("无特殊")["state"] == ALLERGY_EMPTY_PAST
    assert allergy_reference("既往体健")["state"] == ALLERGY_NO_MENTION
    assert allergy_reference("无药物过敏史")["state"] == ALLERGY_DENIED
    ref = allergy_reference("对青霉素过敏")
    assert ref["state"] == ALLERGY_AFFIRMED
    assert ref["allergens"] == ["青霉素"]
    # 肯定但过敏原提取失败仍是 affirmed（allergens 空），不静默降为无参照
    unextractable = allergy_reference("既往有过敏史")
    assert unextractable["state"] == ALLERGY_AFFIRMED and unextractable["allergens"] == []


def test_allergy_reference_denied_carries_negation_evidence():
    ref = allergy_reference("否认药物过敏史")
    assert ref["state"] == ALLERGY_DENIED
    assert ref["negation_evidence"] and not ref["affirm_evidence"]
    assert ref["allergens"] == []


# ---------- 切片 5：聚合骨架（skip 原因 / 样本小计 / 字段统计三段） ----------


def test_empty_verdict_counts_covers_four_verdicts():
    counts = empty_verdict_counts()
    assert counts == {"命中": 0, "部分": 0, "错": 0, "不评": 0}
    assert set(VERDICTS) == {VERDICT_HIT, VERDICT_PARTIAL, VERDICT_MISS, VERDICT_SKIP}


def test_field_stats_skeleton_with_consumer_extras():
    """字段统计骨架：四档计数/有效评分数/命中率 + 调用方附加统计并入尾部。"""
    rows = [
        {"verdict": VERDICT_HIT, "fabricated": False, "verdict_source": "v1"},
        {"verdict": VERDICT_HIT, "fabricated": True, "verdict_source": "judge"},
        {"verdict": VERDICT_PARTIAL, "fabricated": False, "verdict_source": "judge"},
        {"verdict": VERDICT_SKIP, "fabricated": False, "verdict_source": "v1"},
    ]
    stats = field_stats(
        rows, "chief_complaint",
        extra=lambda field_rows: {
            "fabricated_count": sum(1 for f in field_rows if f["fabricated"])
        },
    )
    assert stats["label"] == "主诉"
    assert stats["counts"] == {"命中": 2, "部分": 1, "错": 0, "不评": 1}
    assert stats["valid"] == 3
    assert stats["hit_rate"] == round(2 / 3, 4)
    assert stats["hit_partial_rate"] == 1.0
    assert stats["fabricated_count"] == 1
    # 键序冻结：骨架五键在前，调用方附加统计殿后（产物字节序 = 既有口径）
    assert list(stats) == [
        "label", "counts", "valid", "hit_rate", "hit_partial_rate", "fabricated_count",
    ]


def test_field_stats_without_valid_rows_yields_none_rates():
    stats = field_stats([{"verdict": VERDICT_SKIP}], "allergy_history")
    assert stats["valid"] == 0
    assert stats["hit_rate"] is None and stats["hit_partial_rate"] is None
    assert list(stats) == ["label", "counts", "valid", "hit_rate", "hit_partial_rate"]


def test_per_field_stats_spans_form_field_order():
    samples = [{"fields": [
        {"field_key": "diagnosis", "verdict": VERDICT_HIT},
        {"field_key": "diagnosis", "verdict": VERDICT_MISS},
    ]}]
    stats = per_field_stats(samples)
    assert list(stats) == list(DRAFT_FIELD_KEYS)  # 表单键序
    assert stats["diagnosis"]["counts"][VERDICT_HIT] == 1
    assert stats["diagnosis"]["valid"] == 2
    assert stats["chief_complaint"]["valid"] == 0  # 无行 → 零计数不炸


def test_tally_skip_reasons_and_sample_totals():
    """skip 原因小计 + 样本小计（total/scored/skipped/skip_reasons 键序冻结）。"""
    samples = [
        {"scored": True, "skip_reason": None},
        {"scored": False, "skip_reason": "gold 缺失（无 report，无法评分）"},
        {"scored": False, "skip_reason": "未产出初稿（status=failed）"},
        {"scored": False, "skip_reason": "gold 缺失（无 report，无法评分）"},
    ]
    assert tally_skip_reasons(samples) == {
        "gold 缺失（无 report，无法评分）": 2, "未产出初稿（status=failed）": 1,
    }
    totals = sample_totals(samples)
    assert totals == {
        "total": 4, "scored": 1, "skipped": 3,
        "skip_reasons": {"gold 缺失（无 report，无法评分）": 2,
                         "未产出初稿（status=failed）": 1},
    }
    assert list(totals) == ["total", "scored", "skipped", "skip_reasons"]


def test_overall_stats_aggregates_sample_counts():
    """全局口径骨架：样本级 counts 汇总 + 有效评分数 + 命中率（键序冻结）。"""
    samples = [
        {"counts": {VERDICT_HIT: 5, VERDICT_PARTIAL: 1, VERDICT_MISS: 1, VERDICT_SKIP: 1}},
        {"counts": {VERDICT_HIT: 4, VERDICT_PARTIAL: 1, VERDICT_MISS: 1, VERDICT_SKIP: 2}},
    ]
    stats = overall_stats(samples)
    assert stats["counts"] == {"命中": 9, "部分": 2, "错": 2, "不评": 3}
    assert stats["valid"] == 13
    assert stats["hit_rate"] == round(9 / 13, 4)
    assert stats["hit_partial_rate"] == round(11 / 13, 4)
    assert list(stats) == ["counts", "valid", "hit_rate", "hit_partial_rate"]
    empty = overall_stats([])
    assert empty["valid"] == 0 and empty["hit_rate"] is None


# ---------- 切片 6：单一来源守卫（三消费方 + 历史导出路径） ----------


def test_consumers_share_kernel_objects_as_single_source():
    """三个消费方与 evals.score 的历史导出名都指向内核同一对象（不是复制品）。"""
    assert evals.score.normalize_text is normalize_text
    assert evals.score.analyze_allergy is gold.analyze_allergy
    assert evals.score.EMPTY_GOLD_TEXTS is EMPTY_GOLD_TEXTS
    assert evals.score.GOLD_KEY_TO_FIELD is GOLD_KEY_TO_FIELD
    assert evals.score.VERDICT_HIT is VERDICT_HIT  # 档位词汇的历史 import 路径
    assert evals.score_semantic.normalize_text is normalize_text
    assert evals.score_semantic.GOLD_KEY_TO_FIELD is GOLD_KEY_TO_FIELD
    assert evals.fewshot.normalize_text is normalize_text
    assert evals.fewshot.GOLD_KEY_TO_FIELD is GOLD_KEY_TO_FIELD


def test_kernel_does_not_depend_on_its_consumers():
    """内核独立成 module：不得 import 任何消费方（score/score_semantic/fewshot/
    verify_gate/run），依赖方向单向（消费方 → 内核）。

    按 AST 检查真实 import 语句（docstring 提及消费方模块名不算依赖）。
    """
    import ast

    tree = ast.parse(Path(gold.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    forbidden = {
        "evals.score", "evals.score_semantic", "evals.fewshot",
        "evals.verify_gate", "evals.run", "evals._judge_client", "evals.output",
    }
    assert not (imported & forbidden), imported & forbidden
