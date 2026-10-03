"""金标（Gold）语义内核：null 纪律与金标语义一次编码，三个消费方共用（票 #36 / spec #31）。

「金标 = 评测用的标准答案数据」——IMCS-21 中文报告六字段映射到初稿字段，以及围绕
它的确定性语义，此前在三个消费方各自编码（或近重复）：

- 第一口径评分（evals.score）：null 纪律、键映射、归一化的原定义处
- 第二口径评分（evals.score_semantic）：判定条目构建二次编码空金标判定与过敏史拆分
- 检索样例构建（evals.fewshot）：金标六字段映射 + 归一化 + 过敏史拆分的样例侧复写

本模块把这些语义收敛为单一来源（键映射 / 空金标三态 / 文本归一化 / 过敏史拆分 /
两口径共用的聚合骨架）；消费方只消费，不再自带分支。判定规则本身各有归属：
字符重合度内核（LCS 切块与阈值）与第一口径判定规则留在 evals.score，语义判定
rubric 留在 evals.score_semantic，锚点启发式留在 evals.fewshot。

公共 interface（后续 pass engine / 渲染层在此之上构建）：

- ``GOLD_KEY_TO_FIELD`` / ``FIELD_TO_GOLD_KEY`` —— 金标中文键 ↔ 初稿字段键（六字段；
  查体不在 gold、过敏史走既往史拆分，均不在映射内）
- ``normalize_text`` —— 评分归一化（全角→半角、小写、中文数字→阿拉伯、去空白标点）
- ``gold_state`` / ``gold_is_empty`` —— 空金标口径三态：缺键/null、空白/空表述、非空
  （前两态 = 「对话未提及」期望：模型应 null）
- ``analyze_allergy`` —— gold 既往史的过敏表述文本分析（denied/affirmed/None）
- ``allergy_reference`` —— 过敏史参照四态（既往史为空 / 无过敏表述 / 否认 / 肯定），
  过敏史分支的 null 纪律一次编码
- ``VERDICT_*`` / ``VERDICTS`` —— 判定档位词汇（两口径同词表，聚合骨架在此计数）
- ``empty_verdict_counts`` / ``field_stats`` / ``per_field_stats`` /
  ``tally_skip_reasons`` / ``sample_totals`` / ``overall_stats`` —— 聚合骨架：
  skip 原因小计、样本小计、字段统计三段一处实现，两口径共用（口径特有统计以
  ``extra`` 钩子并入，不进骨架）

evals.score 对 ``GOLD_KEY_TO_FIELD`` / ``EMPTY_GOLD_TEXTS`` / ``normalize_text`` /
``analyze_allergy`` / ``VERDICT_*`` 保留同名再导出（历史 import 路径仍可用，
先例 evals.run_dir 抽离后的 evals.run）；单一来源始终是本模块。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from app.extraction import DRAFT_FIELD_KEYS
from evals.run_dir import FIELD_LABELS

#: gold 报告中文键 → 初稿字段键（六字段自动比对映射；查体/过敏史不在其中，走特殊规则）。
GOLD_KEY_TO_FIELD: dict[str, str] = {
    "主诉": "chief_complaint",
    "现病史": "present_illness",
    "既往史": "past_history",
    "辅助检查": "auxiliary_examination",
    "诊断": "diagnosis",
    "建议": "treatment_plan",
}

#: 反向映射：初稿字段键 → gold 中文键（查体/过敏史不在其中，走特殊规则）。
FIELD_TO_GOLD_KEY: dict[str, str] = {v: k for k, v in GOLD_KEY_TO_FIELD.items()}

# ---- 判定档位词汇（两口径同词表；聚合骨架在此词汇上计数） ----
VERDICT_HIT = "命中"
VERDICT_PARTIAL = "部分"
VERDICT_MISS = "错"
VERDICT_SKIP = "不评"
VERDICTS = (VERDICT_HIT, VERDICT_PARTIAL, VERDICT_MISS, VERDICT_SKIP)

#: gold 归一化后与「空」等价的全集：整字段无实质内容 → 模型应 null（对话未提及）。
EMPTY_GOLD_TEXTS = frozenset(
    {"无", "暂无", "未见", "未做", "未查", "无特殊", "正常", "-", "/", ""}
)

# ---- 空金标口径三态 ----
#: 缺键 / null：gold 报告没有该字段条目。
GOLD_MISSING = "missing"
#: 空白 / 空表述：归一化后落在 EMPTY_GOLD_TEXTS 全集内。
GOLD_EMPTY_TEXT = "empty-text"
#: 非空：gold 有实质内容，模型应为非空（null = 遗漏）。
GOLD_NONEMPTY = "nonempty"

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
#: 单字中文数字映射；「十」按 10 处理（两位以上组合数字不换算，见 normalize_text）。
_CN_DIGIT_MAP = str.maketrans(
    {"一": "1", "二": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7",
     "八": "8", "九": "9", "两": "2", "零": "0", "〇": "0", "十": "10"}
)
_PUNCT_RE = re.compile(
    r"[\s\u3000，。；：、！？—…·‘’“”「」『』（）《》【】〈〉"
    r".,;:!?\"'()\[\]{}<>|/\\~\-_=+*&^%$#@`]+"
)

# ---- 过敏史拆分 ----
#: 过敏表述的关键词（拆分与「模型仅提及过敏」降档判定的公共词元）。
ALLERGY_KEYWORD = "过敏"
_ALLERGY_KEYWORD = ALLERGY_KEYWORD
#: 前置否认：「否认/无/未有/未见/没有/不」+ ≤6 个非标点字 + 行尾（紧邻「过敏」）。
_ALLERGY_NEG_BEFORE_RE = re.compile(r"(?:否认|无|未有|未见|没有|不)[^，。；：、,;]{0,6}$")
#: 后置否认：「过敏史无 / 过敏史否认」类（必须带「史」，避免「过敏，无皮疹」误判）。
_ALLERGY_NEG_AFTER_RE = re.compile(r"史(?:否认|无|未见|没有)")
#: 过敏原提取：「过敏」前 ≤4 字，剥掉连接词/副词前缀。
_ALLERGEN_CONTEXT = 4
_ALLERGEN_PREFIX_RE = re.compile(r"^(?:疑似|既往|对|有|曾|和|与|及|的|患|伴)+")

#: 过敏史参照四态：前两态无参照（不评/样例 null），后两态给出期望。
ALLERGY_EMPTY_PAST = "empty-past"  # 既往史为空/空表述 → 无参照
ALLERGY_NO_MENTION = "no-mention"  # 既往史无过敏表述 → 无参照
ALLERGY_DENIED = "denied"          # 否认过敏 → 期望模型 null
ALLERGY_AFFIRMED = "affirmed"      # 肯定过敏 → 期望非空且含过敏原


def normalize_text(text: str | None) -> str:
    """评分归一化：全角→半角、小写、中文数字→阿拉伯数字、去空白与标点符号。"""
    if not text:
        return ""
    halfwidth = text.translate(_FULLWIDTH_MAP).lower()
    return _PUNCT_RE.sub("", halfwidth.translate(_CN_DIGIT_MAP))


def gold_state(gold_text: str | None) -> str:
    """gold 文本三态：GOLD_MISSING / GOLD_EMPTY_TEXT / GOLD_NONEMPTY。

    空金标口径（null 纪律的第一段）一次编码：前两态 = 「对话未提及」期望，
    模型应 null；区分缺省与空表述供调用方在规则说明里溯源。
    """
    if gold_text is None:
        return GOLD_MISSING
    if normalize_text(gold_text) in EMPTY_GOLD_TEXTS:
        return GOLD_EMPTY_TEXT
    return GOLD_NONEMPTY


def gold_is_empty(gold_text: str | None) -> bool:
    """gold 为空（缺键/null/空白/空表述全集）→ True：期望模型 null。"""
    return gold_state(gold_text) != GOLD_NONEMPTY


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


def allergy_reference(past_history_text: str | None) -> dict:
    """gold 既往史 → 过敏史参照（null 纪律一次编码，三个消费方共用）。

    state 四态：
      empty-past —— 既往史为空/空表述（缺键/null/EMPTY_GOLD_TEXTS）→ 无参照
      no-mention —— 既往史无过敏表述 → 无参照
      denied     —— 否认过敏 → 期望模型 null（非空 = 编造）
      affirmed   —— 肯定过敏 → 期望非空且文本含过敏原（allergens 可能为空：
                    提取失败时按「仅提及过敏 = 部分」降档，不静默降为无参照）

    返回 {"state": ..., "allergens": [...], "negation_evidence": [...],
    "affirm_evidence": [...]}；无参照两态的证据与过敏原为空列表。
    """
    if gold_is_empty(past_history_text):
        return {
            "state": ALLERGY_EMPTY_PAST,
            "allergens": [],
            "negation_evidence": [],
            "affirm_evidence": [],
        }
    analysis = analyze_allergy(past_history_text)
    if analysis["mode"] is None:
        return {
            "state": ALLERGY_NO_MENTION,
            "allergens": [],
            "negation_evidence": [],
            "affirm_evidence": [],
        }
    return {"state": analysis["mode"], **analysis}


# ---- 聚合骨架：skip 原因 / 样本小计 / 字段统计三段，两口径共用 ----


def empty_verdict_counts() -> dict[str, int]:
    """四档计数的零值初始化（样本级/字段级计数器的同构起点）。"""
    return {verdict: 0 for verdict in VERDICTS}


def _rate_stats_block(counts: dict[str, int]) -> dict:
    """counts → counts/valid/hit_rate/hit_partial_rate 尾段（键序冻结，单处实现）。

    field_stats（行级计数）与 overall_stats（样本级 counts 汇总）的公共尾段：
    有效评分数 = 命中+部分+错 三档之和；无有效评分时两率为 None。调用方在其
    前并键（field_stats 的 label）或其后并键（extra 钩子 / 口径特有总数）。
    """
    valid = counts[VERDICT_HIT] + counts[VERDICT_PARTIAL] + counts[VERDICT_MISS]
    return {
        "counts": counts,
        "valid": valid,
        "hit_rate": round(counts[VERDICT_HIT] / valid, 4) if valid else None,
        "hit_partial_rate": (
            round((counts[VERDICT_HIT] + counts[VERDICT_PARTIAL]) / valid, 4) if valid else None
        ),
    }


def field_stats(
    rows: list[dict],
    field_key: str,
    *,
    extra: Callable[[list[dict]], dict] | None = None,
) -> dict:
    """一组同名字段的判定结果 → 计数 + 有效评分数 + 命中率（无有效评分时为 None）。

    骨架产出 label/counts/valid/hit_rate/hit_partial_rate 五键（键序冻结；
    counts 之后的尾段与 overall_stats 同源，见 _rate_stats_block）；
    口径特有统计经 extra 钩子并入尾部（v1 的编造条目数、v2 的判定层档位数），
    不在骨架内分支。调用方传入的 rows 只需带 verdict 键（extra 自取所需键）。
    """
    counts = {verdict: sum(1 for f in rows if f["verdict"] == verdict) for verdict in VERDICTS}
    stats: dict = {"label": FIELD_LABELS[field_key], **_rate_stats_block(counts)}
    if extra is not None:
        stats.update(extra(rows))
    return stats


def per_field_stats(
    samples: list[dict],
    *,
    field_keys: Iterable[str] = DRAFT_FIELD_KEYS,
    extra: Callable[[list[dict]], dict] | None = None,
) -> dict[str, dict]:
    """逐字段统计（键序 = 表单顺序）：聚合骨架 field_stats 的全字段展开。"""
    return {
        field_key: field_stats(
            [f for s in samples for f in s["fields"] if f["field_key"] == field_key],
            field_key,
            extra=extra,
        )
        for field_key in field_keys
    }


def tally_skip_reasons(samples: list[dict]) -> dict[str, int]:
    """skip 原因小计：未评分样本的 skip_reason 计数（两口径同构段）。"""
    reasons: dict[str, int] = {}
    for sample in samples:
        if sample["scored"]:
            continue
        reason = sample["skip_reason"]
        reasons[reason] = reasons.get(reason, 0) + 1
    return reasons


def sample_totals(samples: list[dict]) -> dict:
    """样本小计：总数 / 有效评分 / 跳过 / 跳过原因（键序冻结，两口径同构段）。"""
    scored = [s for s in samples if s["scored"]]
    return {
        "total": len(samples),
        "scored": len(scored),
        "skipped": len(samples) - len(scored),
        "skip_reasons": tally_skip_reasons(samples),
    }


def overall_stats(samples: list[dict]) -> dict:
    """全局口径骨架：样本级 counts 汇总 + 有效评分数 + 命中率/命中+部分率。

    键序冻结（counts/valid/hit_rate/hit_partial_rate，尾段与 field_stats 同源，
    见 _rate_stats_block）；口径特有总数（如 v1 的编造条目数）由调用方在其上
    并入，不在骨架内分支。
    """
    counts = {verdict: sum(s["counts"][verdict] for s in samples) for verdict in VERDICTS}
    return _rate_stats_block(counts)
