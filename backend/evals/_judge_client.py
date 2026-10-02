"""evals 判定/核验层的共享 LLM 客户端底座（#27 score_semantic 与 #29 verify_gate 共用）。

判定层（evals.score_semantic.SemanticJudge）与核验层（evals.verify_gate.FieldVerifier）
是两个独立 rubric 的 LLM pass，但「调 Ollama 结构化输出 → 解析 {fields:[...]} 信封 →
样本级响应缓存 → 服务端崩溃谷填充 → 失败重试一次」这套传输与解析骨架在两模块中
原为逐字近似的重复实现（code review 修复项 A）——本模块抽其公共部分，行为与抽离前
逐字节一致：缓存键值、错误消息口吻、重试语义均有回归测试锚定
（backend/tests/test_eval_judge_client.py）。两层各自的 rubric / schema / prompt /
矛盾处置链语义不同，仍留在各自模块，不在此共享。

公共面（两层均直接使用）：

- ``ChatCallable`` —— 可注入 chat 传输类型（app.ollama_extractor 同型）
- ``default_transport`` —— ollama Client.chat 默认传输（延迟导入）
- ``parse_fields_response`` —— 结构化输出信封解析（错误类型与逐条校验由调用层注入，
  错误消息沿用各层「判定层/核验层」原口吻）
- ``cache_key`` —— 样本级响应缓存键（prompt 版本由调用层传入，键值与历史实现
  逐字节一致，既有 run 目录缓存不失效）
- ``call_with_retry`` —— 重试骨架（失败经 on_error 钩子处置后重试，全部失败抛
  最后异常；判定层借闭包传递矛盾修正指令）
- ``pad_prompt`` / ``PROMPT_CHAR_FLOOR`` / ``PAD_LINE`` —— 服务端崩溃谷规避
  （常量唯一源；score_semantic 的 JUDGE_PROMPT_CHAR_FLOOR / _JUDGE_PAD_LINE 与
  verify_gate 的 PROMPT_CHAR_FLOOR / _PAD_LINE 是本模块常量的别名，沿用既有
  文档与测试锚点）
- ``field_text`` —— 初稿字段值 → 非空文本（原 score_semantic._field_text 升为
  公共 API，核验层与判定层共用）
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Callable

from evals.score import normalize_text

logger = logging.getLogger(__name__)

#: chat 可调用类型（与 app.ollama_extractor 同型）。
ChatCallable = Callable[..., Any]

# ---- 服务端 bug 规避（2026-10-03 实测，Ollama 0.35.0 + qwen3.6:35b-a3b 经隧道） ----
#: prompt 总长（system+user，字符）落入约 2600–4200（~1700–2900 token）区间时，
#: 服务端确定性触发 CUDA illegal memory access（500）；更长 prompt 走多批处理反而
#: 稳定（实测 ≥4200 字符 benign、~5900 字符真实载荷、~9900 字符填充载荷全过，
#: 短/中载荷全崩；think 键与 format 有无均不影响）。规避：user prompt 不足下限时
#: 用无操作指令行确定性填充（pad_prompt，判定语义即 rubric 复述，零数据集原文）。
#: 服务端修复后移除：删本常量、PAD_LINE 与两层的 prompt 构造尾部填充调用即可。
PROMPT_CHAR_FLOOR = 6000
PAD_LINE = "请严格依据转写内容判定，同义改写不改变一致性，未提及的内容判为无转写依据。\n"


def default_transport(base_url: str, timeout_s: float) -> ChatCallable:
    """默认传输：ollama 库 Client.chat（延迟导入，mock 测试无需安装）。"""
    from ollama import Client

    return Client(host=base_url, timeout=timeout_s).chat


def field_text(model_value: object) -> str | None:
    """初稿字段值 → 非空文本（None/空白视为空，同 v1 的 _model_texts 语义）。"""
    text = model_value.get("text") if isinstance(model_value, dict) else None
    if not isinstance(text, str) or normalize_text(text) == "":
        return None
    return text


def cache_key(
    prompt_version: str, model: str, sample_id: str,
    items: list[dict], segments: list[dict],
) -> str:
    """样本级响应缓存键 = sha256(prompt 版本 + 模型 + 样本条目 + 转写内容)。

    转写分段只取 id/speaker/text 三键（产物里的时间码等不进键）。键值必须与
    抽离前两处 ``_cache_key`` 逐字节一致（既有 run 目录缓存不失效），已知输入的
    键值由 test_eval_judge_client 锚定。
    """
    payload = {
        "prompt_version": prompt_version,
        "model": model,
        "sample_id": sample_id,
        "items": items,
        "segments": [
            {k: seg.get(k) for k in ("id", "speaker", "text")} for seg in segments
        ],
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_fields_response(
    response: Any,
    expected_keys: list[str],
    *,
    layer: str,
    entry_label: str,
    error: type[Exception],
    validate_item: Callable[[object, str], dict],
) -> dict[str, dict]:
    """解析结构化输出信封 {fields:[...]} → {field_key: 条目}。

    layer / entry_label 只进错误消息（「判定层/判定条目」「核验层/核验条目」，
    口吻逐字沿用抽离前实现）；error 为该层的响应错误类型；validate_item 为
    逐条防御式校验（各层枚举/形态规则不同）。请求外的未知条目忽略（不改变
    各层权威范围）；缺条目/重复条目/形态不合法抛 error。
    """
    content = getattr(getattr(response, "message", None), "content", None)
    if not isinstance(content, str) or not content.strip():
        raise error(f"{layer}未返回文本内容：{content!r}")
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        logger.warning("%s输出不是合法 JSON：%r", layer, content[:200])
        raise error(f"{layer}输出不是合法 JSON：{exc}") from exc
    fields = data.get("fields") if isinstance(data, dict) else None
    if not isinstance(fields, list):
        raise error(f"{layer}输出缺少 fields 数组")
    result: dict[str, dict] = {}
    for item in fields:
        key = item.get("field_key") if isinstance(item, dict) else None
        if key not in expected_keys:
            continue  # 请求外的未知条目：忽略（权威范围由各层代码决定）
        if key in result:
            raise error(f"字段 {key} 的{entry_label}重复")
        result[key] = validate_item(item, key)
    missing = [key for key in expected_keys if key not in result]
    if missing:
        raise error(f"{layer}缺条目：{('、'.join(missing))}")
    return result


def call_with_retry(
    call: Callable[[], Any],
    *,
    attempts: int,
    on_error: Callable[[Exception], None] | None = None,
) -> Any:
    """重试骨架：最多 attempts 次调用 call()，异常经 on_error 处置后进入下一次，
    全部失败抛最后异常。

    on_error 用于记日志或为下一次调用准备修正上下文（判定层的矛盾修正指令
    经闭包可变状态传递，见 score_semantic._call_with_retry）；「重试一次还是
    附修正指令重判」的策略差异归调用层，本函数只提供统一的尝试循环。
    """
    last_exc: Exception | None = None
    for _ in range(attempts):
        try:
            return call()
        except Exception as exc:  # 传输/解析/结构失败一律进入下一次尝试
            last_exc = exc
            if on_error is not None:
                on_error(exc)
    assert last_exc is not None
    raise last_exc


def pad_prompt(text: str, system_len: int) -> str:
    """服务端崩溃谷规避：system+user 总长不足下限时用无操作指令行确定性填充。

    见 PROMPT_CHAR_FLOOR 注释；服务端修复后随常量一并移除。
    """
    deficit = PROMPT_CHAR_FLOOR - system_len - len(text)
    if deficit > 0:
        text += "\n" + PAD_LINE * (deficit // len(PAD_LINE) + 1)
    return text
