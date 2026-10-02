"""字段级评分：对 T3 产出的 run 目录离线重算，不触网络不触模型（幂等）。

用法（在 backend/ 目录）：

    .venv/bin/python -m evals.score data/runs/<run_id>

读 run 目录（run.json 枚举样本 + 逐样本 JSON，格式见 evals.run 模块 docstring），
逐样本逐字段打分，产物写回 run 目录：

  scores.json  机器可读评分：逐样本逐字段判定与证据（覆盖率/精确度/重叠内容）、
               汇总（每字段命中率 / 编造条目 / 病种维度）、规则常量（阈值溯源）
  scores.md    人工过目表格：判定规则口径、每字段命中率、病种维度、编造条目、
               逐样本明细（模型文本 vs gold 文本原文对照，带「人工改判」与
               「待医生复核」空列——自动判定可被人工推翻）

判定规则（确定性、可解释；阈值写死并同步落盘到 scores.json 的 rules 节）：

  通用（gold 六字段 主诉/现病史/既往史/辅助检查/诊断/建议 → 初稿对应字段）：
    gold 为空（缺键 / null / 空白 / 空表述如「无」「暂无」，全集见
    EMPTY_GOLD_TEXTS）→ 模型应为 null：null = 命中（null 正确）；
    非空 = 错，并计 1 条编造条目
    gold 非空 → 模型 null/空白 = 错（遗漏）；双非空做文本比对：
      归一化后贪心最长公共子串切重叠块（每块 ≥ 2 字）：
        coverage  = 重叠块覆盖的 gold 字符占比（查全）
        precision = 重叠块覆盖的模型字符占比（查准，防整段照抄对话充数）
        coverage ≥ 0.60 且 precision ≥ 0.30 → 命中
        coverage ≥ 0.30（未达命中门槛亦落此档）→ 部分
        否则 → 错
  查体（physical_examination）：IMCS-21 gold 无此字段 → 同「gold 为空」规则
    （模型 null = 正确；非 null = 错并计编造条目）
  过敏史（allergy_history）：从 gold 既往史拆分判定——
    含否认表述（否认/无/未有/未见/没有/不 + ≤6 字 + 「过敏」，或「过敏史…无/否认」）
      → 模型应 null：null = 命中；非空 = 错并计编造
    含肯定过敏表述 → 模型应非空且文本含 gold 过敏原（过敏原 = 「过敏」前 ≤4 字
      剥连接词）：全部含 = 命中；部分含或仅提及「过敏」= 部分（gold 肯定过敏但
      过敏原提取失败时，模型仅提及「过敏」也落部分档）；null = 错（遗漏）
    既往史为空或无过敏表述 → 不评（不计入命中率分母）
  样本级跳过：status ≠ draft_ready / draft 为 null / gold 整体缺失 → 整样本不评

文本归一化：全角→半角、英文小写、去空白与标点符号、中文数字（一~九/两/零/〇）
→ 阿拉伯数字（「十」→ 10，两位以上组合数字不换算，可能低估覆盖度，人工改判兜底）。

幂等：score_run 是 run 目录既有文件的纯函数，产物不含时间戳，重复运行逐字节一致。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from app.contracts import draft_field_labels
from app.extraction import DRAFT_FIELD_KEYS
from evals.output import dump_json, md_cell

#: 字段中文名：契约 schema description 的派生视图（ADR-0008 唯一源，
#: 经 app.contracts.draft_field_labels 取，不手抄 pdf_export 的旧映射）。
FIELD_LABELS = draft_field_labels()

#: gold 报告中文键 → 初稿字段键（六字段自动比对映射）。
GOLD_KEY_TO_FIELD: dict[str, str] = {
    "主诉": "chief_complaint",
    "现病史": "present_illness",
    "既往史": "past_history",
    "辅助检查": "auxiliary_examination",
    "诊断": "diagnosis",
    "建议": "treatment_plan",
}

#: 反向映射：初稿字段键 → gold 中文键（查体/过敏史不在其中，走特殊规则）。
_FIELD_TO_GOLD_KEY = {v: k for k, v in GOLD_KEY_TO_FIELD.items()}

# ---- 判定档位 ----
VERDICT_HIT = "命中"
VERDICT_PARTIAL = "部分"
VERDICT_MISS = "错"
VERDICT_SKIP = "不评"
_VERDICTS = (VERDICT_HIT, VERDICT_PARTIAL, VERDICT_MISS, VERDICT_SKIP)

# ---- 阈值（写死；scores.json 的 rules 节与 scores.md 口径节与此同源） ----
#: gold 覆盖度 ≥ 0.60 且模型精确度 ≥ 0.30 → 命中。
HIT_COVERAGE_MIN = 0.60
#: 覆盖度 ∈ [0.30, 0.60) → 部分（覆盖达标但精确度不足的降档也落此档）。
PARTIAL_COVERAGE_MIN = 0.30
#: 命中的查准下限：模型文本中被 gold 覆盖的占比过低（大量超出 gold）→ 降为部分。
HIT_PRECISION_MIN = 0.30
#: 重叠块最小字符数（贪心最长公共子串按 ≥2 字切块，单字不计证据）。
CHUNK_MIN_CHARS = 2
#: 重叠块数上限（防御性；正常医疗字段文本远达不到）。
MAX_CHUNKS = 64

#: gold 归一化后与「空」等价的全集：整字段无实质内容 → 模型应 null。
EMPTY_GOLD_TEXTS = frozenset(
    {"无", "暂无", "未见", "未做", "未查", "无特殊", "正常", "-", "/", ""}
)

# ---- 文本归一化 ----
_FULLWIDTH_MAP = {
    ord(full): ord(half)
    for full, half in zip(
        "０１２３４５６７８９"
        "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
        "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
        "0123456789"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz",
    )
}
#: 单字中文数字映射；「十」按 10 处理（两位以上组合数字不换算，见模块 docstring）。
_CN_DIGIT_MAP = str.maketrans(
    {"一": "1", "二": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7",
     "八": "8", "九": "9", "两": "2", "零": "0", "〇": "0", "十": "10"}
)
_PUNCT_RE = re.compile(
    r"[\s\u3000，。；：、！？—…·‘’“”「」『』（）《》【】〈〉"
    r".,;:!?\"'()\[\]{}<>|/\\~\-_=+*&^%$#@`]+"
)

# ---- 过敏史拆分 ----
_ALLERGY_KEYWORD = "过敏"
#: 前置否认：「否认/无/未有/未见/没有/不」+ ≤6 个非标点字 + 行尾（紧邻「过敏」）。
_ALLERGY_NEG_BEFORE_RE = re.compile(r"(?:否认|无|未有|未见|没有|不)[^，。；：、,;]{0,6}$")
#: 后置否认：「过敏史无 / 过敏史否认」类（必须带「史」，避免「过敏，无皮疹」误判）。
_ALLERGY_NEG_AFTER_RE = re.compile(r"史(?:否认|无|未见|没有)")
#: 过敏原提取：「过敏」前 ≤4 字，剥掉连接词/副词前缀。
_ALLERGEN_CONTEXT = 4
_ALLERGEN_PREFIX_RE = re.compile(r"^(?:疑似|既往|对|有|曾|和|与|及|的|患|伴)+")


def normalize_text(text: str | None) -> str:
    """评分归一化：全角→半角、小写、中文数字→阿拉伯数字、去空白与标点符号。"""
    if not text:
        return ""
    halfwidth = text.translate(_FULLWIDTH_MAP).lower()
    return _PUNCT_RE.sub("", halfwidth.translate(_CN_DIGIT_MAP))


def _longest_common_run(a: str, b: str) -> tuple[int, int, int] | None:
    """a/b 的最长公共子串 → (长度, a 起点, b 起点)；无公共字符返回 None。

    并列取 a 中最先出现者（同行内再取 b 最先），保证确定性。
    """
    best_len = 0
    best_i = best_j = 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        a_char = a[i - 1]
        for j in range(1, len(b) + 1):
            if a_char == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best_len:
                    best_len, best_i, best_j = cur[j], i - cur[j], j - cur[j]
        prev = cur
    if best_len == 0:
        return None
    return best_len, best_i, best_j


def overlap_analysis(gold_norm: str, model_norm: str) -> dict:
    """贪心最长公共子串切块：产出重叠内容列表 + 覆盖度（查全）+ 精确度（查准）。

    每轮取两侧剩余文本的最长公共子串记为一块，并从两侧各移除一次该块——
    gold 中重复出现的内容需要模型同样出现两次才计两次覆盖。
    """
    gold_work, model_work = gold_norm, model_norm
    chunks: list[str] = []
    covered_gold = covered_model = 0
    while len(chunks) < MAX_CHUNKS:
        match = _longest_common_run(gold_work, model_work)
        if match is None or match[0] < CHUNK_MIN_CHARS:
            break
        length, gi, mj = match
        chunks.append(gold_work[gi : gi + length])
        covered_gold += length
        covered_model += length
        gold_work = gold_work[:gi] + gold_work[gi + length :]
        model_work = model_work[:mj] + model_work[mj + length :]
    return {
        "overlap_chunks": chunks,
        "coverage": round(covered_gold / len(gold_norm), 4) if gold_norm else 1.0,
        "precision": round(covered_model / len(model_norm), 4) if model_norm else 1.0,
    }


def analyze_allergy(past_history_text: str | None) -> dict:
    """从 gold 既往史拆分过敏史参照：denied（应 null）/ affirmed（应含过敏原）/ None。

    过敏原 = 肯定表述中「过敏」前 ≤4 字剥连接词（如「对青霉素过敏」→ 青霉素）。
    肯定表述但过敏原提取失败（前缀全是连接词等）时仍返回 affirmed（allergens 为空），
    由评分侧按「模型仅提及过敏 = 部分」降档处理，不静默降为「不评」。
    同时含否认与肯定表述时以肯定为准（宁可多报待人工复核，不吞过敏原）。
    """
    text = normalize_text(past_history_text)
    allergens: list[str] = []
    negation_evidence: list[str] = []
    affirm_evidence: list[str] = []
    start = 0
    while True:
        idx = text.find(_ALLERGY_KEYWORD, start)
        if idx < 0:
            break
        start = idx + len(_ALLERGY_KEYWORD)
        before = text[max(0, idx - 8) : idx]
        after = text[idx + len(_ALLERGY_KEYWORD) : idx + len(_ALLERGY_KEYWORD) + 4]
        if _ALLERGY_NEG_BEFORE_RE.search(before) or _ALLERGY_NEG_AFTER_RE.match(after):
            negation_evidence.append(text[max(0, idx - 8) : idx + 6])
            continue
        allergen = _ALLERGEN_PREFIX_RE.sub("", text[max(0, idx - _ALLERGEN_CONTEXT) : idx])
        if allergen:
            allergens.append(allergen)
        affirm_evidence.append(text[max(0, idx - 6) : idx + 6])
    if affirm_evidence:
        # 肯定表述即 affirmed（含正则未提取到过敏原的情形，评分侧按「仅提及过敏=部分」降档）
        mode = "affirmed"
    elif negation_evidence:
        mode = "denied"
    else:
        mode = None
    return {
        "mode": mode,
        "allergens": allergens,
        "negation_evidence": negation_evidence,
        "affirm_evidence": affirm_evidence,
    }


def _field_result(
    field_key: str,
    verdict: str,
    rule: str,
    *,
    gold_text: str | None = None,
    model_text: str | None = None,
    coverage: float | None = None,
    precision: float | None = None,
    overlap_chunks: list[str] | None = None,
    fabricated: bool = False,
    allergens: list[str] | None = None,
    matched_allergens: list[str] | None = None,
) -> dict:
    """单字段判定结果的统一形态（键恒定，便于机器消费与表格渲染）。"""
    return {
        "field_key": field_key,
        "field_label": FIELD_LABELS[field_key],
        "verdict": verdict,
        "rule": rule,
        "gold_text": gold_text,
        "model_text": model_text,
        "coverage": coverage,
        "precision": precision,
        "overlap_chunks": overlap_chunks or [],
        "fabricated": fabricated,
        "allergens": allergens,
        "matched_allergens": matched_allergens,
    }


def _model_texts(model_value: dict | None) -> tuple[str | None, str]:
    """初稿字段值 → (原始文本, 归一化文本)；空白文本视为空（同 null 语义）。"""
    text = model_value.get("text") if isinstance(model_value, dict) else None
    return text, normalize_text(text)


def _verdict_from_analysis(analysis: dict) -> tuple[str, str]:
    """三档判定 + 带数字的规则说明（覆盖度/精确度进结果，人工可核对）。"""
    coverage, precision = analysis["coverage"], analysis["precision"]
    if coverage >= HIT_COVERAGE_MIN and precision >= HIT_PRECISION_MIN:
        verdict = VERDICT_HIT
    elif coverage >= PARTIAL_COVERAGE_MIN:
        verdict = VERDICT_PARTIAL
    else:
        verdict = VERDICT_MISS
    rule = (
        f"文本比对（gold覆盖 {coverage:.1%}，模型精确度 {precision:.1%}，"
        f"重叠 {len(analysis['overlap_chunks'])} 块）"
    )
    return verdict, rule


def _score_text_field(field_key: str, model_value: dict | None, gold_text: str | None) -> dict:
    """通用字段评分：gold 空 → null 语义；双非空 → 三档文本比对。"""
    gold_norm = normalize_text(gold_text)
    gold_missing = gold_text is None
    gold_empty = gold_missing or gold_norm in EMPTY_GOLD_TEXTS
    model_text, model_norm = _model_texts(model_value)
    model_empty = model_text is None or model_norm == ""
    empty_prefix = "gold缺省" if gold_missing else "gold空表述"

    if gold_empty:
        if model_empty:
            return _field_result(
                field_key, VERDICT_HIT, f"{empty_prefix}·null正确",
                gold_text=gold_text, model_text=model_text,
            )
        return _field_result(
            field_key, VERDICT_MISS, f"{empty_prefix}·模型非空（计编造）",
            gold_text=gold_text, model_text=model_text, fabricated=True,
        )
    if model_empty:
        return _field_result(
            field_key, VERDICT_MISS, "gold非空·模型null（遗漏）",
            gold_text=gold_text, model_text=model_text,
        )

    analysis = overlap_analysis(gold_norm, model_norm)
    verdict, rule = _verdict_from_analysis(analysis)
    return _field_result(
        field_key, verdict, rule,
        gold_text=gold_text, model_text=model_text,
        coverage=analysis["coverage"], precision=analysis["precision"],
        overlap_chunks=analysis["overlap_chunks"],
    )


def _score_allergy_field(model_value: dict | None, past_gold_text: str | None) -> dict:
    """过敏史评分：从 gold 既往史拆分参照（否认→应 null；肯定→应含过敏原）。"""
    model_text, model_norm = _model_texts(model_value)
    model_empty = model_text is None or model_norm == ""
    past_norm = normalize_text(past_gold_text)

    if past_gold_text is None or past_norm in EMPTY_GOLD_TEXTS:
        return _field_result(
            "allergy_history", VERDICT_SKIP, "过敏史·既往史为空（不评）",
            gold_text=past_gold_text, model_text=model_text,
        )
    reference = analyze_allergy(past_gold_text)
    if reference["mode"] is None:
        return _field_result(
            "allergy_history", VERDICT_SKIP, "过敏史·既往史无过敏表述（不评）",
            gold_text=past_gold_text, model_text=model_text,
        )
    if reference["mode"] == "denied":
        if model_empty:
            return _field_result(
                "allergy_history", VERDICT_HIT, "过敏史·既往史否认过敏·null正确",
                gold_text=past_gold_text, model_text=model_text,
            )
        return _field_result(
            "allergy_history", VERDICT_MISS, "过敏史·既往史否认过敏·模型非空（计编造）",
            gold_text=past_gold_text, model_text=model_text, fabricated=True,
        )

    # gold 肯定过敏：模型应非空且文本含过敏原
    allergens = reference["allergens"]
    if model_empty:
        return _field_result(
            "allergy_history", VERDICT_MISS, "过敏史·gold肯定过敏·模型null（遗漏）",
            gold_text=past_gold_text, model_text=model_text, allergens=allergens,
        )
    matched = [allergen for allergen in allergens if allergen in model_norm]
    if allergens and len(matched) == len(allergens):
        return _field_result(
            "allergy_history", VERDICT_HIT,
            f"过敏史·含全部gold过敏原（{'、'.join(allergens)}）",
            gold_text=past_gold_text, model_text=model_text,
            allergens=allergens, matched_allergens=matched,
        )
    if not allergens and _ALLERGY_KEYWORD in model_norm:
        return _field_result(
            "allergy_history", VERDICT_PARTIAL,
            "过敏史·gold肯定过敏但未提取到过敏原·模型仅提及过敏（部分）",
            gold_text=past_gold_text, model_text=model_text,
            allergens=allergens, matched_allergens=[],
        )
    if matched:
        return _field_result(
            "allergy_history", VERDICT_PARTIAL,
            f"过敏史·含部分gold过敏原（{len(matched)}/{len(allergens)}：{'、'.join(matched)}）",
            gold_text=past_gold_text, model_text=model_text,
            allergens=allergens, matched_allergens=matched,
        )
    if _ALLERGY_KEYWORD in model_norm:
        return _field_result(
            "allergy_history", VERDICT_PARTIAL, "过敏史·提及过敏但未含gold过敏原",
            gold_text=past_gold_text, model_text=model_text,
            allergens=allergens, matched_allergens=[],
        )
    return _field_result(
        "allergy_history", VERDICT_MISS, "过敏史·与gold过敏原不符",
        gold_text=past_gold_text, model_text=model_text,
        allergens=allergens, matched_allergens=[],
    )


def score_sample(product: dict) -> dict:
    """单样本评分：status/draft/gold 任一不满足 → 整样本跳过（记原因，不进比率）。"""
    result: dict = {
        "sample_id": product.get("sample_id"),
        "disease": product.get("disease") or "未知",
        "status": product.get("status"),
        "scored": False,
        "skip_reason": None,
        "counts": {verdict: 0 for verdict in _VERDICTS},
        "fields": [],
    }
    if product.get("status") != "draft_ready" or product.get("draft") is None:
        result["skip_reason"] = f"未产出初稿（status={product.get('status')}）"
        return result
    gold = product.get("gold")
    report = gold.get("report") if isinstance(gold, dict) else None
    if report is None:
        result["skip_reason"] = "gold 缺失（无 report，无法评分）"
        return result

    draft = product.get("draft") or {}
    fields: list[dict] = []
    for field_key in DRAFT_FIELD_KEYS:
        if field_key == "allergy_history":
            fields.append(_score_allergy_field(draft.get(field_key), report.get("既往史")))
        elif field_key in _FIELD_TO_GOLD_KEY:
            fields.append(
                _score_text_field(
                    field_key, draft.get(field_key), report.get(_FIELD_TO_GOLD_KEY[field_key])
                )
            )
        else:  # physical_examination：IMCS-21 gold 无查体字段 → 走 gold 缺省规则
            fields.append(_score_text_field(field_key, draft.get(field_key), None))
    result["fields"] = fields
    result["scored"] = True
    for field in fields:
        result["counts"][field["verdict"]] += 1
    return result


def _field_stats(rows: list[dict], field_key: str) -> dict:
    """一组同名字段的判定结果 → 计数 + 有效评分数 + 命中率（无有效评分时为 None）。"""
    counts = {verdict: sum(1 for f in rows if f["verdict"] == verdict) for verdict in _VERDICTS}
    valid = counts[VERDICT_HIT] + counts[VERDICT_PARTIAL] + counts[VERDICT_MISS]
    return {
        "label": FIELD_LABELS[field_key],
        "counts": counts,
        "valid": valid,
        "hit_rate": round(counts[VERDICT_HIT] / valid, 4) if valid else None,
        "hit_partial_rate": (
            round((counts[VERDICT_HIT] + counts[VERDICT_PARTIAL]) / valid, 4) if valid else None
        ),
        "fabricated_count": sum(1 for f in rows if f["fabricated"]),
    }


def summarize(samples: list[dict]) -> dict:
    """汇总：样本总数 / 每字段命中率 / 编造条目 / 病种维度 / 全局口径。"""
    scored = [s for s in samples if s["scored"]]
    skipped = [s for s in samples if not s["scored"]]

    per_field = {
        field_key: _field_stats(
            [f for s in scored for f in s["fields"] if f["field_key"] == field_key], field_key
        )
        for field_key in DRAFT_FIELD_KEYS
    }
    fabrications = [
        {
            "sample_id": s["sample_id"],
            "disease": s["disease"],
            "field_key": f["field_key"],
            "field_label": f["field_label"],
            "model_text": f["model_text"],
            "rule": f["rule"],
        }
        for s in scored
        for f in s["fields"]
        if f["fabricated"]
    ]
    per_disease: dict[str, dict] = {}
    for disease in sorted({s["disease"] for s in scored}):
        group = [s for s in scored if s["disease"] == disease]
        per_disease[disease] = {
            "scored_sample_count": len(group),
            "per_field": {
                field_key: _field_stats(
                    [f for s in group for f in s["fields"] if f["field_key"] == field_key],
                    field_key,
                )
                for field_key in DRAFT_FIELD_KEYS
            },
        }

    total_counts = {verdict: sum(s["counts"][verdict] for s in scored) for verdict in _VERDICTS}
    valid = total_counts[VERDICT_HIT] + total_counts[VERDICT_PARTIAL] + total_counts[VERDICT_MISS]
    skip_reasons: dict[str, int] = {}
    for sample in skipped:
        skip_reasons[sample["skip_reason"]] = skip_reasons.get(sample["skip_reason"], 0) + 1
    return {
        "sample_totals": {
            "total": len(samples),
            "scored": len(scored),
            "skipped": len(skipped),
            "skip_reasons": skip_reasons,
        },
        "per_field": per_field,
        "fabrications": fabrications,
        "per_disease": per_disease,
        "overall": {
            "counts": total_counts,
            "valid": valid,
            "hit_rate": round(total_counts[VERDICT_HIT] / valid, 4) if valid else None,
            "hit_partial_rate": (
                round((total_counts[VERDICT_HIT] + total_counts[VERDICT_PARTIAL]) / valid, 4)
                if valid
                else None
            ),
            "fabrication_count": len(fabrications),
        },
    }


def rules_doc() -> dict:
    """规则常量落盘（scores.json 与 scores.md 口径与此同源，报告直接引用）。"""
    return {
        "verdicts": {
            VERDICT_HIT: "gold 与模型一致（含 gold 为空时模型 null 正确）",
            VERDICT_PARTIAL: "部分一致（覆盖度达部分档，或命中档查准不足降档）",
            VERDICT_MISS: "不一致（遗漏 / 无重叠 / gold 为空但模型非空 / 应 null 而非空）",
            VERDICT_SKIP: "不评（整样本跳过，或过敏史无 gold 信号；不计入命中率分母）",
        },
        "thresholds": {
            "hit_coverage_min": HIT_COVERAGE_MIN,
            "hit_precision_min": HIT_PRECISION_MIN,
            "partial_coverage_min": PARTIAL_COVERAGE_MIN,
            "chunk_min_chars": CHUNK_MIN_CHARS,
        },
        "gold_field_mapping": GOLD_KEY_TO_FIELD,
        "null_semantics": (
            "gold 为空（缺键/null/空白/空表述）→ 模型应 null：null=命中；非空=错并计编造条目"
        ),
        "physical_examination": "IMCS-21 gold 无查体字段 → 模型 null=命中；非 null=错并计编造条目",
        "allergy_history": (
            "gold 既往史含否认过敏表述→模型应 null；含肯定过敏表述→应非空且文本含过敏原；"
            "无过敏表述或为空→不评"
        ),
        "empty_gold_texts": sorted(EMPTY_GOLD_TEXTS),
        "text_normalization": (
            "全角→半角、英文小写、去空白与标点、单字中文数字→阿拉伯数字（「十」→10，"
            "两位以上组合数字不换算，可能低估覆盖度，人工改判兜底）"
        ),
    }


def score_run(run_dir: Path) -> dict:
    """读 run 目录（run.json 枚举 + 逐样本 JSON）→ 完整评分载荷（纯函数，幂等）。"""
    run_dir = Path(run_dir)
    manifest_path = run_dir / "run.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"run 目录缺少 run.json：{run_dir}（应指向 evals.run 产出的 <out>/<run_id> 目录）"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    samples: list[dict] = []
    for entry in manifest.get("samples", []):
        result_path = run_dir / entry["result_file"]
        if not result_path.is_file():
            raise FileNotFoundError(f"样本产物缺失：{result_path}")
        product = json.loads(result_path.read_text(encoding="utf-8"))
        samples.append(score_sample(product))

    return {
        "run_id": manifest.get("run_id"),
        "source": {
            "run_id": manifest.get("run_id"),
            "run_dir": str(run_dir),
            "created_at": manifest.get("created_at"),
            "impl": manifest.get("impl"),
            "model": manifest.get("model"),
            "base_url": manifest.get("base_url"),
            "sample_count": manifest.get("sample_count"),
        },
        "rules": rules_doc(),
        "samples": samples,
        "summary": summarize(samples),
    }


# ---- 人工过目表格（markdown） ----


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def render_markdown(payload: dict) -> str:
    """渲染人工过目表格：规则口径 + 汇总表 + 编造条目 + 逐样本明细（可人工改判）。"""
    source = payload["source"]
    summary = payload["summary"]
    totals = summary["sample_totals"]
    overall = summary["overall"]
    impl_desc = source["impl"] + (f"，模型 {source['model']}" if source.get("model") else "")

    lines: list[str] = [
        f"# 字段级评分 — {payload['run_id']}",
        "",
        f"- 数据来源：run 目录 `{source['run_dir']}`（{source.get('created_at') or '-'}，"
        f"抽取实现 {impl_desc}）",
        f"- 样本：共 {totals['total']} 条，有效评分 {totals['scored']} 条，"
        f"跳过 {totals['skipped']} 条",
        f"- 全局：命中 {overall['counts'][VERDICT_HIT]} / 部分 "
        f"{overall['counts'][VERDICT_PARTIAL]} / 错 {overall['counts'][VERDICT_MISS]} / "
        f"不评 {overall['counts'][VERDICT_SKIP]}（有效评分 {overall['valid']} 项，"
        f"命中率 {_pct(overall['hit_rate'])}，编造条目 {overall['fabrication_count']} 个）",
        "- 机器可读产物：本目录 `scores.json`（逐字段判定/证据/汇总/规则常量同源）",
        "",
        "## 一、判定规则（口径）",
        "",
        f"- **通用（{('、'.join(GOLD_KEY_TO_FIELD))} → 对应初稿字段）**：gold 为空"
        f"（缺键/null/空白/空表述「{'、'.join(sorted(EMPTY_GOLD_TEXTS - {''}))}」）→ 模型应 "
        "null：null=命中，非空=错并计编造；gold 非空 → 模型 null=错（遗漏），双非空做文本比对",
        f"- **文本比对三档**：归一化（{md_cell(rules_doc()['text_normalization'])}）后按"
        f"贪心最长公共子串切重叠块（每块 ≥ {CHUNK_MIN_CHARS} 字）——覆盖度 ≥ "
        f"{HIT_COVERAGE_MIN:.2f} 且精确度 ≥ {HIT_PRECISION_MIN:.2f} 为**命中**；"
        f"覆盖度 ≥ {PARTIAL_COVERAGE_MIN:.2f} 为**部分**；否则为**错**。"
        "覆盖度=gold 被覆盖占比（查全），精确度=模型被覆盖占比（查准，防照抄对话充数）",
        "- **查体**：IMCS-21 gold 无查体字段 → 模型 null=命中；非 null=错并计编造条目",
        "- **过敏史**（从 gold 既往史拆分）：含否认过敏表述 → 模型应 null；含肯定过敏表述 → "
        "应非空且文本含过敏原（全部含=命中，部分含/仅提及过敏=部分，null=错）；无过敏表述或"
        "既往史为空 → 不评",
        "- **整样本跳过**：status ≠ draft_ready / draft 为 null / gold 整体缺失；"
        "**不评**不计入命中率分母",
        "- 自动判定是字符重合度口径，不含医学正确性——请以「人工改判」「待医生复核」两列"
        "人工复核为准",
        "",
    ]

    # 二、每字段命中率汇总
    lines += [
        "## 二、每字段命中率汇总",
        "",
        "| 字段 | 命中 | 部分 | 错 | 不评 | 有效评分数 | 命中率 | 命中+部分率 | 编造条目 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for stats in summary["per_field"].values():
        counts = stats["counts"]
        lines.append(
            f"| {stats['label']} | {counts[VERDICT_HIT]} | {counts[VERDICT_PARTIAL]} "
            f"| {counts[VERDICT_MISS]} | {counts[VERDICT_SKIP]} | {stats['valid']} "
            f"| {_pct(stats['hit_rate'])} | {_pct(stats['hit_partial_rate'])} "
            f"| {stats['fabricated_count']} |"
        )
    lines.append("")

    # 三、病种维度汇总
    lines += [
        "## 三、病种维度汇总",
        "",
        f"| 病种 | 评分样本数 | {' | '.join(FIELD_LABELS[key] for key in DRAFT_FIELD_KEYS)} |",
        f"|---|---|{'---|' * len(DRAFT_FIELD_KEYS)}",
    ]
    for disease, group in summary["per_disease"].items():
        cells = []
        for key in DRAFT_FIELD_KEYS:
            stats = group["per_field"][key]
            cells.append(f"{stats['counts'][VERDICT_HIT]}/{stats['valid']}" if stats["valid"] else "—")
        lines.append(f"| {disease} | {group['scored_sample_count']} | {' | '.join(cells)} |")
    lines += [
        "",
        "单元格 = 命中数/有效评分数（— 表示该字段在本病种无有效评分）。",
        "",
    ]

    # 四、编造条目汇总
    lines += [
        "## 四、编造条目汇总（gold 期望为空但模型非空）",
        "",
        "| 样本 | 病种 | 字段 | 模型文本 | 规则依据 |",
        "|---|---|---|---|---|",
    ]
    if summary["fabrications"]:
        for row in summary["fabrications"]:
            lines.append(
                f"| {row['sample_id']} | {row['disease']} | {row['field_label']} "
                f"| {md_cell(row['model_text'])} | {md_cell(row['rule'])} |"
            )
    else:
        lines.append("| （无） | | | | |")
    lines.append("")

    # 五、逐样本逐字段明细（人工过目表）
    lines += [
        "## 五、逐样本逐字段明细",
        "",
        "| 样本 | 病种 | 字段 | 自动判定 | 依据（规则·重叠内容） | gold 文本 | 模型文本 "
        "| 人工改判（命中/部分/错） | 待医生复核（医学正确性） |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for sample in payload["samples"]:
        if not sample["scored"]:
            lines.append(
                f"| {sample['sample_id']} | {sample['disease']} | （整样本） | "
                f"{VERDICT_SKIP} | {md_cell(sample['skip_reason'])} | | | | |"
            )
            continue
        for field in sample["fields"]:
            evidence = field["rule"]
            if field["overlap_chunks"]:
                evidence += f"；重叠内容：{'、'.join(field['overlap_chunks'])}"
            lines.append(
                f"| {sample['sample_id']} | {sample['disease']} | {field['field_label']} "
                f"| {field['verdict']} | {md_cell(evidence)} "
                f"| {md_cell(field['gold_text'])} | {md_cell(field['model_text'])} | | |"
            )
    lines.append("")
    return "\n".join(lines)


def write_scores(run_dir: Path, payload: dict) -> None:
    """评分产物写回 run 目录：scores.json（机器可读）+ scores.md（人工过目）。"""
    run_dir = Path(run_dir)
    dump_json(run_dir / "scores.json", payload)
    (run_dir / "scores.md").write_text(render_markdown(payload), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="evals.score",
        description="字段级评分：读 T3 run 目录 → 逐样本逐字段离线评分 → scores.json/scores.md 写回 run 目录",
    )
    parser.add_argument("run_dir", type=Path, help="T3 产出的 run 目录（含 run.json 与逐样本 JSON）")
    args = parser.parse_args(argv)

    try:
        payload = score_run(args.run_dir)
    except FileNotFoundError as exc:
        parser.error(str(exc))  # 打印用法与中文提示，退出码 2

    write_scores(args.run_dir, payload)
    summary = payload["summary"]
    field_line = "、".join(
        f"{stats['label']} {stats['counts'][VERDICT_HIT]}/{stats['valid']}"
        for stats in summary["per_field"].values()
    )
    print(
        f"评分完成：有效 {summary['sample_totals']['scored']}/"
        f"{summary['sample_totals']['total']} 条样本，"
        f"编造条目 {summary['overall']['fabrication_count']} 个"
    )
    print(f"每字段 命中/有效：{field_line}")
    print(f"产物：{args.run_dir / 'scores.json'} 与 {args.run_dir / 'scores.md'}")


if __name__ == "__main__":
    main()
