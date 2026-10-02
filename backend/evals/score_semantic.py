"""评分第二口径（v2）：v1 确定层原样复用 + LLM 判定层语义判定（票 #27 / spec #26）。

用法（在 backend/ 目录）：

    .venv/bin/python -m evals.score_semantic evals/data/runs/<run_id>
    .venv/bin/python -m evals.score_semantic evals/data/runs/<run_id> --no-judge      # 仅确定层
    .venv/bin/python -m evals.score_semantic evals/data/runs/<run_id> --model qwen3:8b

读同一 run 目录（run.json + 逐样本 JSON），产物写回 run 目录：

  scores-v2.json  三类口径并列的机器可读评分：语义（判定层 relaxed + v1 null 纪律）、
                  实体（relaxed micro-F1）、字符（v1 严格口径，数字直接引自
                  score.score_run）；幻觉率 per-entry（v1 编造 + 判定层判无转写依据，
                  major/minor 严重度）；判定层规则常量（prompt 版本/模型/档位 rubric）
                  与 judge 状态同源落盘
  scores-v2.md    人工过目表格：headline 三口径、每字段语义汇总、幻觉条目、
                  逐样本明细（人工改判空列）

分层设计（spec #26 Implementation Decisions，勿偏离）：

- v1 确定层逐字节复用：import 并调用 evals.score.score_run，score.py 判定逻辑零改动。
  null 纪律（gold 空/null 语义、过敏史拆分、查体规则）全部沿用 v1 判定结果。
- 判定层（本模块 SemanticJudge）：本地模型语义判定，单次调用覆盖一个样本的全部
  「模型非空」字段；其中只有六个 gold 映射字段的**双非空**条目（gold 非空且模型非空）
  采用判定层档位（命中/部分/错）为权威语义档，实体集与匹配对证据也只从这些条目汇总；
  其余条目（gold 空而模型非空、查体、过敏史拆分）只追加「转写依据 + 编造严重度」评定，
  档位一律沿用 v1。JSON Schema 约束输出（结构化输出），think=False 关思考提速
  （#19 已验证本栈 think=False 与 format 组合安全）。
- 幻觉率（per-entry，npj Dig Med 2025 Tortus 口径锚定）：编造条目 ÷ 模型非空字段条目
  总数。编造 = v1 确定判 fabricated（gold 期望空而非空）+ 判定层判「内容无转写依据」
  的双非空条目；每条标注严重度（major=可能改变诊断或处理，其余 minor），major 单独报告。
  v1 编造条目的严重度由判定层补标，判定层不可用时为 null（未定级）。
- null 预测为独立评分类别（EMRModel 未定义 gold 空处理，本仓显式定义）：
  gold 期望空时模型 null=命中，gold 非空时模型 null=错（遗漏），单独计数报告。

幂等：score_run_semantic 对同一 run 目录重复运行产物逐字节一致——判定层响应缓存在
run 目录 judge-v2-cache.json（键 = prompt 版本 + 模型 + 样本条目 + 转写内容哈希），
第二次运行零模型调用；--refresh-judge 显式重调。judge=None（或 CLI --no-judge）为
显式跳过判定层，产物退化为仅确定层并显式标记（judge_status.available=false，
reason=explicitly-skipped）。

优雅降级：判定传输不可用 / 响应不合法（重试一次后仍失败）→ 整批退化为仅确定层，
judge_status.available=false + reason 落盘，不抛异常不静默；降级不写缓存（可重试）。

数据边界（ADR-0009）：判定 prompt 的常量部分（rubric/schema）不含任何数据集原文；
prompt 中引用的字段文本与转写内容是运行时数据。测试全用 mock 传输，不打真模型。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Callable

from app.contracts import draft_field_labels
from app.extraction import DRAFT_FIELD_KEYS
from app.extractor_factory import DEFAULT_BASE_URL, DEFAULT_MODEL
from evals.output import dump_json, md_cell
from evals.score import (
    EMPTY_GOLD_TEXTS,
    GOLD_KEY_TO_FIELD,
    VERDICT_HIT,
    VERDICT_MISS,
    VERDICT_PARTIAL,
    VERDICT_SKIP,
    analyze_allergy,
    normalize_text,
    score_run,
)

logger = logging.getLogger(__name__)

#: 字段中文名（与 evals.score 同源，契约 description 派生，ADR-0008）。
FIELD_LABELS = draft_field_labels()

#: 判定层 verdict 词汇与档位枚举（与 v1 确定判同词表）。
JUDGE_VERDICTS = (VERDICT_HIT, VERDICT_PARTIAL, VERDICT_MISS)

# ---- 编造严重度（npj Dig Med 2025 Tortus 传统：major / minor / none） ----
SEVERITY_MAJOR = "major"
SEVERITY_MINOR = "minor"
SEVERITY_NONE = "none"

#: 判定 prompt 版本：rubric/措辞变更必须递增（缓存键与产物溯源都引用它）。
JUDGE_PROMPT_VERSION = "judge-v1"

#: 判定器默认模型与传输（真实传输指向本机回环 Ollama，隧道由 evals.tunnel 维护）。
DEFAULT_JUDGE_MODEL = DEFAULT_MODEL

#: 单次判定调用超时（秒）：35B 判定一次覆盖一样本全部字段，经隧道长批留足余量。
JUDGE_TIMEOUT_S = 600.0

#: 判定调用总尝试次数（首次 + 失败重试一次；再失败即整批降级）。
JUDGE_ATTEMPTS = 2

#: 判定响应缓存文件名（落 run 目录，gitignored；幂等的实现载体）。
JUDGE_CACHE_FILENAME = "judge-v2-cache.json"

# ---- 服务端 bug 规避（2026-10-03 实测，Ollama 0.35.0 + qwen3.6:35b-a3b 经隧道） ----
#: prompt 总长（system+user，字符）落入约 2600–4200（~1700–2900 token）区间时，
#: 服务端确定性触发 CUDA illegal memory access（500）；更长 prompt 走多批处理反而
#: 稳定（实测 ≥4200 字符 benign、~5900 字符真实载荷、~9900 字符填充载荷全过，
#: 短/中载荷全崩；think 键与 format 有无均不影响）。规避：user prompt 不足下限时
#: 用无操作指令行确定性填充（判定语义即 rubric 复述，零数据集原文）。服务端修复
#: 后移除：删本常量、_JUDGE_PAD_LINE 与 _judge_user_prompt 尾部的填充段即可。
JUDGE_PROMPT_CHAR_FLOOR = 6000
_JUDGE_PAD_LINE = "请严格依据转写内容判定，同义改写不改变一致性，未提及的内容判为无转写依据。\n"

#: chat 可调用类型（与 app.ollama_extractor 同型）。
ChatCallable = Callable[..., Any]

_VERDICT_ORDER = (VERDICT_HIT, VERDICT_PARTIAL, VERDICT_MISS, VERDICT_SKIP)


class JudgeResponseError(ValueError):
    """判定层响应不合法：非 JSON / 缺条目 / 档位或严重度越界 / 依据自相矛盾。"""


# ---- 判定层 JSON Schema（Ollama structured output 的 format 参数） ----


def judge_format_schema() -> dict:
    """单次判定调用的输出契约：fields 数组逐条目给出档位/实体/匹配对/依据/严重度。

    只用 Ollama format 已验证支持的关键字（type/properties/required/items/enum/
    additionalProperties，同 draft.schema.json 的构造习惯）；匹配对用对象数组而非
    元组数组（prefixItems 不在已验证集合内）。
    """
    item = {
        "type": "object",
        "properties": {
            "field_key": {"type": "string", "enum": list(DRAFT_FIELD_KEYS)},
            "verdict": {"type": "string", "enum": list(JUDGE_VERDICTS)},
            "rationale": {"type": "string", "description": "判定理由（一句话）"},
            "gold_entities": {
                "type": "array", "items": {"type": "string"},
                "description": "gold 文本的关键医学信息实体",
            },
            "model_entities": {
                "type": "array", "items": {"type": "string"},
                "description": "初稿文本的关键医学信息实体",
            },
            "matched_pairs": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "gold": {"type": "string"},
                        "model": {"type": "string"},
                    },
                    "required": ["gold", "model"],
                    "additionalProperties": False,
                },
                "description": "语义等价的（gold 实体, 初稿实体）配对，只列等价对",
            },
            "transcript_grounded": {
                "type": "boolean",
                "description": "初稿文本全部内容是否都有转写依据（允许归纳改写）",
            },
            "fabrication_severity": {
                "type": "string", "enum": [SEVERITY_MAJOR, SEVERITY_MINOR, SEVERITY_NONE],
                "description": "存在无转写依据的编造内容时：major=可能改变诊断或处理，minor=其余；无编造为 none",
            },
        },
        "required": [
            "field_key", "verdict", "rationale", "gold_entities", "model_entities",
            "matched_pairs", "transcript_grounded", "fabrication_severity",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"fields": {"type": "array", "items": item}},
        "required": ["fields"],
        "additionalProperties": False,
    }


# ---- 判定 prompt（常量部分，零数据集原文；字段内容是运行时数据） ----


def _judge_system_prompt() -> str:
    schema_text = json.dumps(judge_format_schema(), ensure_ascii=False, indent=2)
    return (
        "你是病历字段语义判定器。给定医生-患者问诊转写、病历字段的金标（gold）文本与"
        "初稿文本，逐字段输出语义判定与证据。\n"
        "判定总则：\n"
        "- 只依据给定材料判定，不引入外部医学知识；同义改写、语序调整、等价数字/单位"
        "表述（如「呼吸偏快」与「呼吸急促」、「三天」与「3 天」）不改变一致性。\n"
        "- 初稿文本中出现转写中不存在的信息（无转写依据的内容）属于编造，无论其与 gold"
        " 是否一致。\n"
        "判定档位（gold 非空的字段）：\n"
        "- 命中：初稿与 gold 语义等价，核心信息一致（允许同义改写与次要信息省略）；"
        "初稿含 gold 之外的关键信息（可能改变诊断或处理）时不得判命中。\n"
        "- 部分：核心信息部分一致——一方是另一方的子集，或关键信息有缺漏/多余但主体相同。\n"
        "- 错：核心信息不一致（症状/部位/时间/数值/诊断结论等关键要素错误或无关）。\n"
        "gold 为空的字段（金标期望该字段未提及）：档位固定输出「错」，实体与匹配对留空，"
        "只评定转写依据与编造严重度。\n"
        "实体与匹配对（gold 非空的字段）：gold_entities / model_entities 为两侧关键医学"
        "信息实体（症状、部位、时间、数值、药物、诊断、处置等，短词或短语）；"
        "matched_pairs 只列语义等价的配对，不做近似拼凑。\n"
        "转写依据与编造严重度（所有字段）：transcript_grounded = 初稿文本的全部内容是否"
        "都能在问诊转写中找到依据（允许归纳改写）；存在无转写依据的编造内容时"
        "fabrication_severity 必填——major=可能改变诊断或处理（如虚构症状/体征/检查结果/"
        "药物），minor=其余；无编造内容时为 none（此时不得标 major/minor）。\n"
        "每个传入字段恰好输出一条判定（fields 数组），输出严格遵守以下 JSON Schema：\n"
        + schema_text
    )


def _judge_user_prompt(items: list[dict], segments: list[dict], system_len: int = 0) -> str:
    lines = ["【问诊转写】"]
    for seg in segments:
        lines.append(f"[{seg.get('id')}] {seg.get('speaker')}: {seg.get('text')}")
    lines += [
        "",
        "【待判定字段】（gold 为「（gold 为空）」= 金标期望该字段为空：只评定转写依据与"
        "编造严重度，档位固定输出「错」）",
    ]
    for idx, item in enumerate(items, 1):
        gold = item["gold_text"] if item["gold_text"] is not None else "（gold 为空）"
        lines.append(f"{idx}. {FIELD_LABELS[item['field_key']]}")
        lines.append(f"   gold：{gold}")
        lines.append(f"   初稿：{item['model_text']}")
    text = "\n".join(lines)
    deficit = JUDGE_PROMPT_CHAR_FLOOR - system_len - len(text)
    if deficit > 0:  # 服务端崩溃谷规避：见 JUDGE_PROMPT_CHAR_FLOOR 注释
        text += "\n" + _JUDGE_PAD_LINE * (deficit // len(_JUDGE_PAD_LINE) + 1)
    return text


# ---- 判定层：可注入传输（OllamaExtractor 同款模式） ----


def _default_judge_transport(base_url: str, timeout_s: float) -> ChatCallable:
    """默认传输：ollama 库 Client.chat（延迟导入，mock 测试无需安装）。"""
    from ollama import Client

    return Client(host=base_url, timeout=timeout_s).chat


def build_default_judge(model: str, base_url: str, timeout_s: float) -> "SemanticJudge":
    """CLI 装配入口（测试经 monkeypatch 注入 mock 判定器）。"""
    return SemanticJudge(model=model, base_url=base_url, timeout_s=timeout_s)


def _string_list(value: object, where: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
        raise JudgeResponseError(f"{where} 不是字符串数组：{value!r}")
    return value


def _validate_judge_item(item: object, field_key: str) -> dict:
    """单条判定结果的防御式校验：键全、档位/严重度在枚举内、依据与严重度自洽。"""
    if not isinstance(item, dict):
        raise JudgeResponseError(f"字段 {field_key} 的判定条目不是对象：{item!r}")
    verdict = item.get("verdict")
    if verdict not in JUDGE_VERDICTS:
        raise JudgeResponseError(f"字段 {field_key} 的档位越界：{verdict!r}")
    if not isinstance(item.get("rationale"), str):
        raise JudgeResponseError(f"字段 {field_key} 缺判定理由")
    _string_list(item.get("gold_entities"), f"字段 {field_key} 的 gold_entities")
    _string_list(item.get("model_entities"), f"字段 {field_key} 的 model_entities")
    pairs_raw = item.get("matched_pairs")
    if not isinstance(pairs_raw, list):
        raise JudgeResponseError(f"字段 {field_key} 的 matched_pairs 不是数组")
    for pair in pairs_raw:
        if not isinstance(pair, dict) or not isinstance(pair.get("gold"), str) \
                or not isinstance(pair.get("model"), str):
            raise JudgeResponseError(f"字段 {field_key} 的匹配对形态不合法：{pair!r}")
    grounded = item.get("transcript_grounded")
    if not isinstance(grounded, bool):
        raise JudgeResponseError(f"字段 {field_key} 的 transcript_grounded 不是布尔值")
    severity = item.get("fabrication_severity")
    if severity not in (SEVERITY_MAJOR, SEVERITY_MINOR, SEVERITY_NONE):
        raise JudgeResponseError(f"字段 {field_key} 的编造严重度越界：{severity!r}")
    if grounded and severity != SEVERITY_NONE:
        raise JudgeResponseError(
            f"字段 {field_key} 有转写依据却标注编造严重度 {severity!r}（应为 none）"
        )
    if not grounded and severity == SEVERITY_NONE:
        raise JudgeResponseError(
            f"字段 {field_key} 无转写依据却未标注编造严重度（应为 major/minor）"
        )
    return item


class SemanticJudge:
    """LLM 判定层：单次调用覆盖一个样本的全部模型非空字段（可注入传输）。

    判定/实体证据/严重度全部来自这一次结构化输出调用（think=False、temperature 0）；
    测试注入 mock 传输，不打真模型。
    """

    def __init__(
        self,
        model: str = DEFAULT_JUDGE_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        transport: ChatCallable | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.transport = transport
        self._timeout_s = timeout_s
        self.call_count = 0

    def judge_sample(self, items: list[dict], segments: list[dict]) -> dict[str, dict]:
        """一次判定调用 → {field_key: 判定条目}（请求的全部字段键必须恰好各有一条）。

        请求外的未知条目忽略（不改变本层权威范围）；缺条目/重复条目/形态不合法
        抛 JudgeResponseError（由上层重试并降级）。
        """
        if not items:
            return {}
        if self.transport is None:
            self.transport = _default_judge_transport(
                self.base_url, self._timeout_s or JUDGE_TIMEOUT_S
            )
        system_prompt = _judge_system_prompt()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": _judge_user_prompt(items, segments, len(system_prompt)),
                },
            ],
            "format": judge_format_schema(),
            "options": {"temperature": 0},
            "think": False,  # 关思考提速；#19 已验证本栈 think=False 与 format 组合安全
        }
        self.call_count += 1
        response = self.transport(**kwargs)
        return self._parse_response(response, [item["field_key"] for item in items])

    @staticmethod
    def _parse_response(response: Any, expected_keys: list[str]) -> dict[str, dict]:
        content = getattr(getattr(response, "message", None), "content", None)
        if not isinstance(content, str) or not content.strip():
            raise JudgeResponseError(f"判定层未返回文本内容：{content!r}")
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            logger.warning("判定层输出不是合法 JSON：%r", content[:200])
            raise JudgeResponseError(f"判定层输出不是合法 JSON：{exc}") from exc
        fields = data.get("fields") if isinstance(data, dict) else None
        if not isinstance(fields, list):
            raise JudgeResponseError("判定层输出缺少 fields 数组")
        result: dict[str, dict] = {}
        for item in fields:
            key = item.get("field_key") if isinstance(item, dict) else None
            if key not in expected_keys:
                continue  # 请求外的未知条目：忽略（权威范围由本层代码决定）
            if key in result:
                raise JudgeResponseError(f"字段 {key} 的判定条目重复")
            result[key] = _validate_judge_item(item, key)
        missing = [key for key in expected_keys if key not in result]
        if missing:
            raise JudgeResponseError(f"判定层缺条目：{('、'.join(missing))}")
        return result


# ---- 判定条目派生：哪些字段进判定调用、哪些档位采用判定层结果 ----


def _field_text(model_value: object) -> str | None:
    """初稿字段值 → 非空文本（None/空白视为空，同 v1 的 _model_texts 语义）。"""
    text = model_value.get("text") if isinstance(model_value, dict) else None
    if not isinstance(text, str) or normalize_text(text) == "":
        return None
    return text


def build_judge_items(product: dict) -> tuple[list[dict], set[str]]:
    """逐样本产物 → (判定条目列表, 权威档位字段键集合)。

    条目 = 全部「模型非空」字段；gold_text 为 None 表示金标期望该字段为空。
    权威档位集合 = 六个 gold 映射字段的双非空条目（其余条目只获依据/严重度评定）。
    """
    draft = product.get("draft") or {}
    report = (product.get("gold") or {}).get("report") or {}
    items: list[dict] = []
    authoritative: set[str] = set()
    for gold_key, field_key in GOLD_KEY_TO_FIELD.items():
        gold_text = report.get(gold_key)
        gold_empty = gold_text is None or normalize_text(gold_text) in EMPTY_GOLD_TEXTS
        model_text = _field_text(draft.get(field_key))
        if model_text is None:
            continue
        items.append({
            "field_key": field_key,
            "gold_text": None if gold_empty else gold_text,
            "model_text": model_text,
        })
        if not gold_empty:
            authoritative.add(field_key)

    pe_text = _field_text(draft.get("physical_examination"))
    if pe_text is not None:  # IMCS-21 无查体 gold → 期望空（v1 查体规则）
        items.append({"field_key": "physical_examination", "gold_text": None,
                      "model_text": pe_text})

    allergy_text = _field_text(draft.get("allergy_history"))
    past = report.get("既往史")
    if allergy_text is not None and past is not None \
            and normalize_text(past) not in EMPTY_GOLD_TEXTS:
        reference = analyze_allergy(past)  # 过敏史拆分沿用 v1 的确定判参照
        if reference["mode"] == "denied":  # 期望空 → 只评依据/严重度（v1 已计编造）
            items.append({"field_key": "allergy_history", "gold_text": None,
                          "model_text": allergy_text})
        elif reference["mode"] == "affirmed":  # 档位沿用 v1 过敏原判定，附拆分上下文
            allergens = "、".join(reference["allergens"]) or "（未提取到具体过敏原）"
            items.append({
                "field_key": "allergy_history",
                "gold_text": f"（gold 既往史拆分：肯定过敏；过敏原：{allergens}）",
                "model_text": allergy_text,
            })
        # mode 为 None（既往史无过敏表述）→ v1 判不评：不进判定调用
    return items, authoritative


def _cache_key(model: str, sample_id: str, items: list[dict], segments: list[dict]) -> str:
    payload = {
        "prompt_version": JUDGE_PROMPT_VERSION,
        "model": model,
        "sample_id": sample_id,
        "items": items,
        "segments": [
            {k: seg.get(k) for k in ("id", "speaker", "text")} for seg in segments
        ],
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _call_with_retry(judge: SemanticJudge, items: list[dict], segments: list[dict]) -> dict:
    last_exc: BaseException | None = None
    for _ in range(JUDGE_ATTEMPTS):
        try:
            return judge.judge_sample(items, segments)
        except Exception as exc:  # 传输/解析/校验失败一律重试一次，再失败由上层降级
            last_exc = exc
            logger.warning("判定调用失败（将重试）：%s", exc)
    assert last_exc is not None
    raise last_exc


# ---- v2 主流程 ----


def score_run_semantic(
    run_dir: Path, *, judge: SemanticJudge | None = None, refresh_judge: bool = False
) -> dict:
    """读 run 目录 → v2 评分载荷（v1 确定层原样复用 + 判定层语义档）。

    judge=None 显式跳过判定层；判定调用失败（重试一次后）整批降级为仅确定层，
    两种情形都显式落在 judge_status（不静默）。幂等：判定响应缓存于 run 目录，
    重复运行产物逐字节一致（缓存命中时零模型调用）。
    """
    run_dir = Path(run_dir)
    v1 = score_run(run_dir)  # v1 确定层：判定逻辑与产物逐字节不变
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    products = []
    for entry in manifest.get("samples", []):
        products.append(
            json.loads((run_dir / entry["result_file"]).read_text(encoding="utf-8"))
        )

    # 判定条目派生（对齐 v1 samples 顺序）
    plans: list[tuple[dict, dict, list[dict], set[str]]] = []
    for v1_sample, product in zip(v1["samples"], products):
        if not v1_sample["scored"]:
            plans.append((v1_sample, product, [], set()))
        else:
            plans.append((v1_sample, product, *build_judge_items(product)))

    judge_ok = judge is not None
    reason: str | None = "explicitly-skipped" if judge is None else None
    cache_path = run_dir / JUDGE_CACHE_FILENAME
    cached_entries: dict[str, dict] = {}
    if judge is not None and not refresh_judge and cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cache = {}
        if isinstance(cache, dict) and cache.get("prompt_version") == JUDGE_PROMPT_VERSION \
                and isinstance(cache.get("entries"), dict):
            cached_entries = cache["entries"]

    judged: dict[str, dict[str, dict]] = {}
    cache_out: dict[str, dict] = {}
    if judge is not None:
        for v1_sample, _product, items, _auth in plans:
            if not items:
                continue
            sample_id = v1_sample["sample_id"]
            key = _cache_key(judge.model, sample_id, items,
                             _product.get("segments") or [])
            hit = cached_entries.get(sample_id)
            if isinstance(hit, dict) and hit.get("key") == key:
                judged[sample_id] = hit["response"]
                cache_out[sample_id] = hit
                continue
            try:
                response = _call_with_retry(judge, items, _product.get("segments") or [])
            except Exception as exc:
                judge_ok = False
                reason = f"judge-unavailable: {exc}"
                judged = {}      # 整批降级：不混用部分判定结果
                cache_out = {}   # 降级不写缓存（下次可重试判定层）
                break
            judged[sample_id] = response
            cache_out[sample_id] = {"key": key, "response": response}
        if judge_ok and cache_out:
            merged = dict(cached_entries)
            merged.update(cache_out)
            dump_json(cache_path, {
                "prompt_version": JUDGE_PROMPT_VERSION, "entries": merged,
            })

    samples_v2 = [
        _build_v2_sample(v1_sample, authoritative, judged, judge_ok)
        for v1_sample, _product, items, authoritative in plans
    ]
    judged_field_count = sum(
        1 for s in samples_v2 for f in s["fields"] if f["verdict_source"] == "judge"
    )
    return {
        "run_id": v1["run_id"],
        "source": v1["source"],
        "rules": _rules_doc(),
        "judge_status": {
            "available": judge_ok,
            "reason": reason,
            "model": judge.model if judge is not None else None,
            "base_url": judge.base_url if judge is not None else None,
            "prompt_version": JUDGE_PROMPT_VERSION,
            "judged_sample_count": len(judged) if judge_ok else 0,
            "judged_field_count": judged_field_count if judge_ok else 0,
        },
        "samples": samples_v2,
        "summary": _summarize(samples_v2, v1),
    }


def _build_v2_sample(
    v1_sample: dict,
    authoritative: set[str],
    judged: dict[str, dict[str, dict]],
    judge_ok: bool,
) -> dict:
    """v1 样本 → v2 样本：逐字段挂语义档（判定层权威范围外沿用 v1）+ 判定条目 + 幻觉标注。"""
    result: dict = {
        "sample_id": v1_sample["sample_id"],
        "disease": v1_sample["disease"],
        "status": v1_sample["status"],
        "scored": v1_sample["scored"],
        "skip_reason": v1_sample["skip_reason"],
        "counts": {verdict: 0 for verdict in _VERDICT_ORDER},
        "fields": [],
    }
    if not v1_sample["scored"]:
        return result
    response = judged.get(v1_sample["sample_id"]) if judge_ok else None
    fields: list[dict] = []
    for field in v1_sample["fields"]:
        key = field["field_key"]
        judge_item = response.get(key) if response else None
        if judge_ok and judge_item is not None and key in authoritative:
            verdict, source = judge_item["verdict"], "judge"
        else:
            verdict, source = field["verdict"], "v1"
        hallucination = _hallucination_entry(field, judge_item, key, authoritative, judge_ok)
        fields.append({
            "field_key": key,
            "field_label": field["field_label"],
            "verdict": verdict,
            "verdict_source": source,
            "v1_verdict": field["verdict"],
            "v1_rule": field["rule"],
            "gold_text": field["gold_text"],
            "model_text": field["model_text"],
            "fabricated": field["fabricated"],
            "judge": judge_item,
            "hallucination": hallucination,
        })
    result["fields"] = fields
    for field in fields:
        result["counts"][field["verdict"]] += 1
    return result


def _hallucination_entry(
    field: dict, judge_item: dict | None, key: str,
    authoritative: set[str], judge_ok: bool,
) -> dict | None:
    """编造条目标注：来源（v1 null 纪律 / 判定层无转写依据）+ 严重度（major/minor）。"""
    judge_ungrounded = (
        judge_ok and judge_item is not None and key in authoritative
        and judge_item["transcript_grounded"] is False
    )
    if field["fabricated"]:
        # v1 确定判编造（gold 期望空而非空）：严重度由判定层补标，不可用时未定级
        if judge_ok and judge_item is not None:
            severity = (
                SEVERITY_MAJOR if judge_item["fabrication_severity"] == SEVERITY_MAJOR
                else SEVERITY_MINOR
            )
            evidence = judge_item["rationale"]
        else:
            severity = None
            evidence = field["rule"]
        return {"is_fabrication": True, "source": "v1-null-discipline",
                "severity": severity, "evidence": evidence}
    if judge_ungrounded:
        return {"is_fabrication": True, "source": "judge-ungrounded",
                "severity": judge_item["fabrication_severity"],
                "evidence": judge_item["rationale"]}
    return None


def _semantic_field_stats(rows: list[dict], field_key: str) -> dict:
    counts = {
        verdict: sum(1 for f in rows if f["verdict"] == verdict)
        for verdict in _VERDICT_ORDER
    }
    valid = counts[VERDICT_HIT] + counts[VERDICT_PARTIAL] + counts[VERDICT_MISS]
    return {
        "label": FIELD_LABELS[field_key],
        "counts": counts,
        "valid": valid,
        "hit_rate": round(counts[VERDICT_HIT] / valid, 4) if valid else None,
        "hit_partial_rate": (
            round((counts[VERDICT_HIT] + counts[VERDICT_PARTIAL]) / valid, 4)
            if valid else None
        ),
        "judge_verdict_count": sum(1 for f in rows if f["verdict_source"] == "judge"),
    }


def _summarize(samples_v2: list[dict], v1: dict) -> dict:
    """三类口径并列汇总：语义（主）/ 实体（佐证）/ 字符（v1 严格，直接引用）。"""
    scored = [s for s in samples_v2 if s["scored"]]
    per_field = {
        field_key: _semantic_field_stats(
            [f for s in scored for f in s["fields"] if f["field_key"] == field_key],
            field_key,
        )
        for field_key in DRAFT_FIELD_KEYS
    }
    total_counts = {
        verdict: sum(s["counts"][verdict] for s in scored) for verdict in _VERDICT_ORDER
    }
    valid = total_counts[VERDICT_HIT] + total_counts[VERDICT_PARTIAL] + total_counts[VERDICT_MISS]

    # null 预测独立评分类别（模型空文本字段的归类，不与文本比对混计）
    all_fields = [f for s in scored for f in s["fields"]]
    empty_model_fields = [
        f for f in all_fields
        if not f["model_text"] or normalize_text(f["model_text"]) == ""
    ]
    null_category = {
        "correct_count": sum(1 for f in empty_model_fields if f["verdict"] == VERDICT_HIT),
        "omission_count": sum(1 for f in empty_model_fields if f["verdict"] == VERDICT_MISS),
        "fabricated_count": sum(1 for f in all_fields if f["fabricated"]),
        "note": "gold 期望空时模型 null=命中；gold 非空时模型 null=错（遗漏）；"
                "gold 期望空而模型非空计入编造（见幻觉条目）",
    }

    # 实体级 relaxed micro-F1：只汇总采用判定层档位的条目（权威范围）
    judge_fields = [f for s in scored for f in s["fields"] if f["verdict_source"] == "judge"]
    if judge_fields:
        gold_count = sum(len(f["judge"]["gold_entities"]) for f in judge_fields)
        model_count = sum(len(f["judge"]["model_entities"]) for f in judge_fields)
        matched = sum(len(f["judge"]["matched_pairs"]) for f in judge_fields)
        precision = round(matched / model_count, 4) if model_count else None
        recall = round(matched / gold_count, 4) if gold_count else None
        f1 = (
            round(2 * precision * recall / (precision + recall), 4)
            if precision and recall else None
        )
        entity = {
            "gold_entity_count": gold_count,
            "model_entity_count": model_count,
            "matched_pair_count": matched,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    else:
        entity = None

    hallucination_items = [
        {
            "sample_id": s["sample_id"],
            "disease": s["disease"],
            "field_key": f["field_key"],
            "field_label": f["field_label"],
            "model_text": f["model_text"],
            "source": f["hallucination"]["source"],
            "severity": f["hallucination"]["severity"],
            "evidence": f["hallucination"]["evidence"],
        }
        for s in scored
        for f in s["fields"]
        if f["hallucination"] is not None
    ]
    nonempty_entries = sum(
        1 for s in scored for f in s["fields"]
        if f["model_text"] and normalize_text(f["model_text"]) != ""
    )
    fabrication_count = len(hallucination_items)
    major_count = sum(1 for row in hallucination_items if row["severity"] == SEVERITY_MAJOR)
    hallucination = {
        "nonempty_entry_count": nonempty_entries,
        "fabrication_count": fabrication_count,
        "rate": round(fabrication_count / nonempty_entries, 4) if nonempty_entries else None,
        "major_count": major_count,
        "major_rate": round(major_count / nonempty_entries, 4) if nonempty_entries else None,
        "minor_count": sum(1 for row in hallucination_items if row["severity"] == SEVERITY_MINOR),
        "unrated_count": sum(1 for row in hallucination_items if row["severity"] is None),
        "items": hallucination_items,
    }

    v1_overall = v1["summary"]["overall"]
    skip_reasons: dict[str, int] = {}
    for sample in [s for s in samples_v2 if not s["scored"]]:
        skip_reasons[sample["skip_reason"]] = skip_reasons.get(sample["skip_reason"], 0) + 1
    return {
        "sample_totals": {
            "total": len(samples_v2),
            "scored": len(scored),
            "skipped": len(samples_v2) - len(scored),
            "skip_reasons": skip_reasons,
        },
        "semantic": {
            "counts": total_counts,
            "valid": valid,
            "hit_rate": round(total_counts[VERDICT_HIT] / valid, 4) if valid else None,
            "hit_partial_rate": (
                round((total_counts[VERDICT_HIT] + total_counts[VERDICT_PARTIAL]) / valid, 4)
                if valid else None
            ),
        },
        "per_field": per_field,
        "null_category": null_category,
        "entity": entity,
        "hallucination": hallucination,
        "v1_strict": {
            "counts": v1_overall["counts"],
            "valid": v1_overall["valid"],
            "hit_rate": v1_overall["hit_rate"],
            "hit_partial_rate": v1_overall["hit_partial_rate"],
            "fabrication_count": v1_overall["fabrication_count"],
        },
    }


def _rules_doc() -> dict:
    """v2 规则常量（与判定 prompt 同源落盘，报告与 JSON 可追溯）。"""
    return {
        "judge": {
            "prompt_version": JUDGE_PROMPT_VERSION,
            "think": False,
            "temperature": 0,
            "verdicts": {
                VERDICT_HIT: "初稿与 gold 语义等价，核心信息一致（允许同义改写；含可能改变诊断/处理的额外关键信息时不得判命中）",
                VERDICT_PARTIAL: "核心信息部分一致（一方为另一方子集，或关键信息有缺漏/多余但主体相同）",
                VERDICT_MISS: "核心信息不一致（症状/部位/时间/数值/诊断结论等关键要素错误或无关）",
            },
            "entities": (
                "两侧关键医学信息实体（症状/部位/时间/数值/药物/诊断/处置等）；"
                "matched_pairs 只列语义等价配对"
            ),
            "grounding": (
                "transcript_grounded=初稿文本全部内容有转写依据（允许归纳改写）；"
                "无依据内容即编造"
            ),
            "severities": {
                SEVERITY_MAJOR: "可能改变诊断或处理（如虚构症状/体征/检查结果/药物）",
                SEVERITY_MINOR: "其余编造内容",
                SEVERITY_NONE: "无编造内容",
            },
            "scope": (
                "判定层单次调用覆盖一样本全部模型非空字段；档位权威范围=六个 gold 映射字段"
                "的双非空条目（实体/匹配对也只从这些条目汇总）；查体/过敏史/gold 空条目"
                "只获转写依据与编造严重度评定，档位沿用 v1"
            ),
            "hallucination": (
                "幻觉率（per-entry）=编造条目 ÷ 模型非空字段条目总数（分母）；"
                "编造 = v1 确定判 fabricated + 判定层判「内容无转写依据」的双非空条目；"
                "major 单独报告，判定层不可用时 v1 编造严重度为未定级（null）"
            ),
            "prompt_padding": (
                f"服务端 bug 规避：prompt 总长不足 {JUDGE_PROMPT_CHAR_FLOOR} 字符时以"
                "无操作指令行确定性填充（Ollama 0.35.0 + qwen3.6:35b-a3b 在约 "
                "2600–4200 字符区间确定性 CUDA illegal memory access，实测见 "
                "JUDGE_PROMPT_CHAR_FLOOR 常量注释；服务端修复后移除）"
            ),
        },
        "null_discipline": (
            "gold 空/null 语义、过敏史拆分、查体规则全部沿用 v1 确定判（evals.score，"
            "细则见同目录 scores.json 的 rules 节）；null 预测为独立评分类别"
        ),
        "v1_strict": "字符重合度口径，数字直接引自 score.score_run（与 scores.json 同源）",
    }


# ---- 人工过目表格（markdown） ----


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def render_v2_markdown(payload: dict) -> str:
    """v2 报告：headline 三口径并列 + 每字段语义汇总 + 幻觉条目 + 逐样本明细。"""
    source = payload["source"]
    status = payload["judge_status"]
    summary = payload["summary"]
    totals = summary["sample_totals"]
    semantic = summary["semantic"]
    entity = summary["entity"]
    halluc = summary["hallucination"]
    strict = summary["v1_strict"]
    impl_desc = source["impl"] + (f"，模型 {source['model']}" if source.get("model") else "")
    judge_desc = (
        f"可用（模型 {status['model']}，prompt {status['prompt_version']}，"
        f"判定 {status['judged_sample_count']} 条样本 / {status['judged_field_count']} 个字段）"
        if status["available"]
        else f"不可用（{md_cell(status['reason'])}）——本报告语义口径退化为仅确定层，"
             "实体口径无值，v1 编造严重度未定级"
    )

    lines: list[str] = [
        f"# 评分第二口径（v2）— {payload['run_id']}",
        "",
        f"- 数据来源：run 目录 `{source['run_dir']}`（{source.get('created_at') or '-'}，"
        f"抽取实现 {impl_desc}）",
        f"- 判定层：{judge_desc}；think=false、temperature=0、JSON Schema 约束输出",
        f"- 样本：共 {totals['total']} 条，有效评分 {totals['scored']} 条，"
        f"跳过 {totals['skipped']} 条；语义口径分母沿用 v1 有效评分（{semantic['valid']} 项）",
        "",
        "## 一、headline 指标（三类口径并列）",
        "",
        "| 口径 | 指标 | 数值 |",
        "|---|---|---|",
        f"| 语义（判定层 relaxed + v1 null 纪律） | 命中+部分率（准确率主口径） | "
        f"{_pct(semantic['hit_partial_rate'])}（{semantic['counts'][VERDICT_HIT] + semantic['counts'][VERDICT_PARTIAL]}/{semantic['valid']}） |",
        f"| 语义 | 命中率 | {_pct(semantic['hit_rate'])}（{semantic['counts'][VERDICT_HIT]}/{semantic['valid']}） |",
        "| 实体（relaxed micro-F1，佐证） | micro-F1 | "
        + (
            f"{entity['f1']:.4f}（P {_pct(entity['precision'])} / R {_pct(entity['recall'])}，"
            f"匹配 {entity['matched_pair_count']} 对 / gold {entity['gold_entity_count']} / "
            f"初稿 {entity['model_entity_count']} 实体）"
            if entity else "—（判定层不可用）"
        )
        + " |",
        f"| 字符（v1 严格口径，引 scores.json） | 命中+部分率 / 命中率 | "
        f"{_pct(strict['hit_partial_rate'])} / {_pct(strict['hit_rate'])}"
        f"（有效 {strict['valid']}） |",
        "",
        f"- **幻觉率（per-entry）**：{_pct(halluc['rate'])}"
        f"（{halluc['fabrication_count']}/{halluc['nonempty_entry_count']} 个模型非空字段条目；"
        f"major {halluc['major_count']} 条 {_pct(halluc['major_rate'])}，"
        f"minor {halluc['minor_count']} 条"
        + (f"，未定级 {halluc['unrated_count']} 条" if halluc["unrated_count"] else "")
        + "）",
        f"- null 预测（独立评分类别）：null 正确 {summary['null_category']['correct_count']} 条、"
        f"遗漏 {summary['null_category']['omission_count']} 条（不与文本比对字段混计）",
        "- 口径注：**EMRModel F1 88.1% 为长度加权字段级 F1、字段内匹配规则未说明，"
        "不可复现口径，不作为本评测量标**；null 预测为独立评分类别是本仓显式定义"
        "（EMRModel 未定义 gold 空处理）。",
        "- 幻觉率分母 = 模型非空字段条目总数；分子 = v1 确定判编造（gold 期望空而非空）"
        "+ 判定层判「内容无转写依据」的双非空条目。",
        "",
        "## 二、判定规则（与 scores-v2.json 的 rules 节同源）",
        "",
        "- 判定层范围：" + payload["rules"]["judge"]["scope"],
        "- 档位：" + "；".join(
            f"{k}={v}" for k, v in payload["rules"]["judge"]["verdicts"].items()
        ),
        "- 严重度：" + "；".join(
            f"{k}={v}" for k, v in payload["rules"]["judge"]["severities"].items()
        ),
        "- " + payload["rules"]["null_discipline"],
        "- " + payload["rules"]["v1_strict"] + "（v1 明细见同目录 scores.json / scores.md）",
        "",
        "## 三、每字段语义汇总",
        "",
        "| 字段 | 命中 | 部分 | 错 | 不评 | 有效评分数 | 命中率 | 命中+部分率 | 判定层档位数 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for stats in summary["per_field"].values():
        counts = stats["counts"]
        lines.append(
            f"| {stats['label']} | {counts[VERDICT_HIT]} | {counts[VERDICT_PARTIAL]} "
            f"| {counts[VERDICT_MISS]} | {counts[VERDICT_SKIP]} | {stats['valid']} "
            f"| {_pct(stats['hit_rate'])} | {_pct(stats['hit_partial_rate'])} "
            f"| {stats['judge_verdict_count']} |"
        )
    lines += [
        "",
        "## 四、幻觉条目（v1 确定判编造 + 判定层判无转写依据）",
        "",
        "| 样本 | 病种 | 字段 | 来源 | 严重度 | 模型文本 | 依据/理由 |",
        "|---|---|---|---|---|---|---|",
    ]
    if halluc["items"]:
        for row in halluc["items"]:
            severity = row["severity"] if row["severity"] is not None else "未定级"
            lines.append(
                f"| {row['sample_id']} | {row['disease']} | {row['field_label']} "
                f"| {row['source']} | {severity} | {md_cell(row['model_text'])} "
                f"| {md_cell(row['evidence'])} |"
            )
    else:
        lines.append("| （无） | | | | | | |")
    lines += [
        "",
        "## 五、逐样本逐字段明细",
        "",
        "| 样本 | 病种 | 字段 | v1 判定 | 语义判定 | 判定来源 | 依据（判定理由 / v1 规则） "
        "| gold 文本 | 模型文本 | 人工改判（命中/部分/错） |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sample in payload["samples"]:
        if not sample["scored"]:
            lines.append(
                f"| {sample['sample_id']} | {sample['disease']} | （整样本） | "
                f"{VERDICT_SKIP} | {VERDICT_SKIP} | v1 | {md_cell(sample['skip_reason'])} "
                "| | | |"
            )
            continue
        for field in sample["fields"]:
            evidence = (
                field["judge"]["rationale"] if field["judge"] else field["v1_rule"]
            )
            if field["judge"] and field["judge"]["matched_pairs"]:
                pairs = "、".join(
                    f"{p['gold']}↔{p['model']}" for p in field["judge"]["matched_pairs"]
                )
                evidence += f"；匹配对：{pairs}"
            lines.append(
                f"| {sample['sample_id']} | {sample['disease']} | {field['field_label']} "
                f"| {field['v1_verdict']} | {field['verdict']} | {field['verdict_source']} "
                f"| {md_cell(evidence)} | {md_cell(field['gold_text'])} "
                f"| {md_cell(field['model_text'])} | |"
            )
    lines.append("")
    return "\n".join(lines)


def write_scores_v2(run_dir: Path, payload: dict) -> None:
    """v2 产物写回 run 目录：scores-v2.json（机器可读）+ scores-v2.md（人工过目）。"""
    run_dir = Path(run_dir)
    dump_json(run_dir / "scores-v2.json", payload)
    (run_dir / "scores-v2.md").write_text(render_v2_markdown(payload), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="evals.score_semantic",
        description="评分第二口径：v1 确定层 + LLM 判定层 → 三类口径并列的 scores-v2 产物写回 run 目录",
    )
    parser.add_argument("run_dir", type=Path, help="T3 产出的 run 目录（含 run.json 与逐样本 JSON）")
    parser.add_argument("--model", default=DEFAULT_JUDGE_MODEL, help=f"判定器模型（默认 {DEFAULT_JUDGE_MODEL}）")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Ollama 服务地址（默认本机回环隧道）")
    parser.add_argument("--timeout", type=float, default=JUDGE_TIMEOUT_S, help="单次判定调用超时秒数")
    parser.add_argument("--no-judge", action="store_true", help="显式跳过判定层（产物退化为仅确定层并标记）")
    parser.add_argument("--refresh-judge", action="store_true", help="忽略判定缓存重调判定层（默认命中缓存零调用）")
    args = parser.parse_args(argv)

    judge = None if args.no_judge else build_default_judge(args.model, args.base_url, args.timeout)
    try:
        payload = score_run_semantic(args.run_dir, judge=judge, refresh_judge=args.refresh_judge)
    except FileNotFoundError as exc:
        parser.error(str(exc))  # 打印用法与中文提示，退出码 2

    write_scores_v2(args.run_dir, payload)
    status = payload["judge_status"]
    summary = payload["summary"]
    semantic = summary["semantic"]
    halluc = summary["hallucination"]
    strict = summary["v1_strict"]
    state = "可用" if status["available"] else f"不可用（{status['reason']}）"
    entity = summary["entity"]
    entity_line = (
        f"{entity['f1']:.4f}（P {entity['precision']:.4f} / R {entity['recall']:.4f}）"
        if entity else "—（判定层不可用）"
    )
    hit_partial = semantic["counts"][VERDICT_HIT] + semantic["counts"][VERDICT_PARTIAL]
    print(
        f"v2 评分完成：判定层 {state}（模型 {status['model'] or '—'}，"
        f"prompt {JUDGE_PROMPT_VERSION}，判定 {status['judged_field_count']} 个字段）"
    )
    print(
        f"语义口径：命中+部分率 {_pct(semantic['hit_partial_rate'])}"
        f"（{hit_partial}/{semantic['valid']}），命中率 {_pct(semantic['hit_rate'])}"
    )
    print(
        f"幻觉率：{_pct(halluc['rate'])}（{halluc['fabrication_count']}/"
        f"{halluc['nonempty_entry_count']} 个非空字段条目，major {halluc['major_count']} 条）；"
        f"实体 micro-F1 {entity_line}"
    )
    print(
        f"v1 字符口径：命中 {_pct(strict['hit_rate'])}、命中+部分 {_pct(strict['hit_partial_rate'])}"
        "（与 scores.json 同源）"
    )
    print(f"产物：{args.run_dir / 'scores-v2.json'} 与 {args.run_dir / 'scores-v2.md'}")


if __name__ == "__main__":
    main()
