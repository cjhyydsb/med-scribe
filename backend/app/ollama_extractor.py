"""Ollama 真实抽取实现：经既有 Extractor 端口注入，替换 FakeExtractor。

设计要点（docs/integration.md「替换为 Ollama 真实现的步骤清单」、
docs/research/ollama-structured-output.md）：
- 走 ollama Python 库原生 API（不走 OpenAI 兼容层，ADR-0006）；
- format = 契约（draft.schema.json）的程序化内联展开视图（ADR-0008 唯一源，
  $defs/$ref 在 app.contracts.inline_schema_refs 展开，无第二份手抄 schema）；
- schema 同时作为文本进 prompt（官方建议，双保险）；
- options temperature 0（抽取任务确定性优先）；
- 传输层可注入：构造参数 transport 传 chat 可调用，默认指向 ollama 库
  Client(host=base_url).chat —— mock 测试不打真服务器；
- 锚点校验：模型输出的分段编号逐个对照输入分段真实 id，不实者剔除；
  锚点全被剔除的字段降为 null 并累计计数（供评测报告读取）。
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

from app.contracts import load_ollama_format_schema, validate_draft_payload
from app.extraction import DRAFT_FIELD_KEYS, Draft, DraftFieldValue, TranscriptSegmentWithId
from app.extractor_factory import DEFAULT_BASE_URL

logger = logging.getLogger(__name__)

#: chat 可调用类型：ollama Client.chat(**kwargs) -> ChatResponse。
ChatCallable = Callable[..., Any]

# think 键决策（固定行为，非运行时旋钮；冒烟顺序与记录见
# docs/research/ollama-structured-output.md §4 与 bench-run-2026-10-02.md §四）：
# 2026-10-02 真机冒烟（Ollama 0.35.0，qwen3.6:35b-a3b，RTX 4080S 32GB）在三种
# 组合中选定 A「请求不带 think 键」——模型思考走响应 message.thinking 独立字段，
# format 的 grammar 约束保证 content 仍是严格符合 schema 的 JSON，思考文本不污染
# 抽取输出（真机两档合计 77 次抽取零 JSON 解析失败、零 schema 违规）。故抽取请求
# 一律不携带 think 键；不启用 think=False（部分版本与 format 组合有 bug），
# 也不用 /no_think 软开关。决策修正已附注于 ADR-0006。


class OllamaExtractionError(ValueError):
    """Ollama 抽取失败：模型输出无法解析为契约初稿。"""


def _default_transport(base_url: str) -> ChatCallable:
    """默认传输层：ollama 库原生 Client.chat。延迟导入，fake 档无需安装 ollama。"""
    from ollama import Client

    return Client(host=base_url).chat


def _build_system_prompt() -> str:
    schema_text = json.dumps(load_ollama_format_schema(), ensure_ascii=False, indent=2)
    # 字段口径与 evals 核验层（evals/verify_gate.py 的 _FIELD_SCOPE_DOC）是「对齐
    # 修正版」关系而非逐字同源：核验侧三处刻意分歧（既往史纳入一般健康背景、
    # 主诉的持续时间/发作次数与口语时间换算划归主诉、诊断不要求规范疾病名），
    # 分歧有意不抽共享文本，明细与理由见对方注释（#29 A/B 实测）。
    prompt = (
        "你是门诊病历抽取引擎。从医生-患者问诊转写中抽取病历初稿的 8 个字段"
        "（主诉/现病史/既往史/过敏史/查体/辅助检查/诊断/处理意见）。\n"
        "总则：只依据转写内容抽取，禁止按医学常识编造：对话未提及的字段一律输出 null；"
        "字段文本用规范病历书面语简洁归纳（保留医学关键信息），不逐字照抄对话，"
        "不得添加转写中没有的信息。\n"
        "字段口径：\n"
        "1. 主诉：一句话点明主要症状（可含持续时间），如「咳嗽咳痰3天」「腹泻伴发热两天」，"
        "不写具体数值与细节。\n"
        "2. 现病史：简明归纳（1~3 句）：起病时间与诱因、主要症状及其变化、重要阴性表现"
        "（无发热/无呕吐等）、已做诊治经过；对话提及精神/胃纳/睡眠等一般情况时"
        "以「精神可，胃纳可」类短句收尾。\n"
        "3. 既往史：仅收本次发病之前的基础疾病/慢性病史/手术史；本次病程内的急性病史"
        "与家族史不放在此（相关背景并入现病史）。\n"
        "4. 过敏史：仅收对话明确提到的药物/食物等过敏；未提及或否认过敏则为 null。\n"
        "5. 查体：互联网问诊通常无法查体，默认 null；仅当转写明确给出查体所见"
        "（医生听诊/查咽部等）时填写，患者家长口述的观察归现病史。\n"
        "6. 辅助检查：仅收对话中已做且给出结果的检验/检查；医生「建议再做」的检查"
        "属于处理意见，不放在此。\n"
        "7. 诊断：用规范疾病名给出最可能的诊断，简短，不展开鉴别诊断列表。\n"
        "8. 处理意见：用一句话紧凑列出医嘱（用药、建议检查、就医提示，顿号分隔），"
        "不用编号列表，不写剂量说明与购买渠道等注释，沿用医生原意。\n"
        "锚点规则：\n"
        "- 转写分段带编号（形如 [3]）：每个非空字段必须在 anchor_segment_ids 中给出"
        "支持该字段的转写分段编号，且只能使用输入中出现过的编号。\n"
        "- 转写中的说话人标记（医生/患者/其他）仅供参考，不作为字段归属的唯一依据。\n"
        "输出必须严格遵守以下 JSON Schema：\n" + schema_text
    )
    return prompt


def _build_user_prompt(segments: list[TranscriptSegmentWithId]) -> str:
    lines = [f"[{seg.id}] {seg.speaker}: {seg.text}" for seg in segments]
    return "请从以下带编号的问诊转写分段中抽取病历初稿：\n" + "\n".join(lines)


def _coerce_anchor_id(entry: object) -> int | None:
    """锚点编号宽松转换：int 直取，纯数字字符串转 int，其余（含 bool）视为无效。"""
    if isinstance(entry, bool):
        return None
    if isinstance(entry, int):
        return entry
    if isinstance(entry, str) and entry.strip().lstrip("-").isdigit():
        return int(entry.strip())
    return None


class OllamaExtractor:
    """真实 Extractor：Ollama 结构化输出抽取病历初稿。

    计数器（实例级累计，供评测报告读取）：
    - dropped_anchor_field_count：锚点全被剔除而降为 null 的字段个数；
    - removed_anchor_id_count：被剔除的不实分段编号总个数。
    """

    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_BASE_URL,
        transport: ChatCallable | None = None,
        *,
        transport_factory: Callable[[str], ChatCallable] | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._transport = transport
        self._transport_factory = transport_factory or _default_transport
        self.dropped_anchor_field_count = 0
        self.removed_anchor_id_count = 0

    def extract(self, segments: list[TranscriptSegmentWithId]) -> Draft:
        if not segments:
            # 无转写分段：无从抽取，全字段未提及（不浪费一次模型调用）
            return Draft.empty()

        transport = self._transport or self._transport_factory(self._base_url)
        self._transport = transport
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": _build_system_prompt()},
                {"role": "user", "content": _build_user_prompt(segments)},
            ],
            "format": load_ollama_format_schema(),
            "options": {"temperature": 0},
            # 不携带 think 键（模块顶部 think 键决策：组合 A，实测修正附注 ADR-0006）
        }
        response = transport(**kwargs)
        data = self._parse_content(response)
        return self._build_draft(data, {seg.id for seg in segments})

    @staticmethod
    def _parse_content(response: Any) -> dict:
        content = getattr(getattr(response, "message", None), "content", None)
        if not isinstance(content, str) or not content.strip():
            raise OllamaExtractionError(f"模型未返回文本内容：{content!r}")
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            logger.warning("模型输出不是合法 JSON：%r", content[:200])
            raise OllamaExtractionError(f"初稿模型输出不是合法 JSON：{exc}") from exc
        if not isinstance(data, dict):
            raise OllamaExtractionError(f"初稿模型输出不是 JSON 对象：{type(data).__name__}")
        return data

    def _build_draft(self, data: dict, known_ids: set[int]) -> Draft:
        fields: dict[str, DraftFieldValue | None] = {}
        for key in DRAFT_FIELD_KEYS:
            value = data.get(key)
            if value is None:
                fields[key] = None
                continue
            if not isinstance(value, dict):
                raise OllamaExtractionError(f"字段 {key} 的模型输出不是对象：{value!r}")
            text = value.get("text")
            if not isinstance(text, str) or not text.strip():
                raise OllamaExtractionError(f"字段 {key} 的 text 为空或不是字符串")
            anchors: list[int] = []
            for entry in value.get("anchor_segment_ids") or []:
                anchor = _coerce_anchor_id(entry)
                if anchor is None or anchor not in known_ids:
                    self.removed_anchor_id_count += 1
                    continue
                if anchor not in anchors:
                    anchors.append(anchor)
            if not anchors:
                # 锚点全被剔除：字段文本失去依据，降为 null 并计数（ADR-0004）
                self.dropped_anchor_field_count += 1
                fields[key] = None
                continue
            fields[key] = DraftFieldValue(text=text, anchor_segment_ids=tuple(anchors))

        draft = Draft(fields)
        validate_draft_payload(draft.to_payload())  # 出口前自校验，违规即抛错落 failed
        return draft
