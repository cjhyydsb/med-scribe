"""evals._judge_client（判定/核验层共享客户端底座）测试。

锚定 #27/#29 code review 修复（抽共享模块去重）的行为不变契约：

- cache_key 与抽离前两处 ``_cache_key`` 实现逐字节一致——固定输入的键值
  逐字锚定（既有 run 目录 judge-v2-cache.json / verifier-gate-cache.json
  的键不失效，缓存命中零模型调用的幂等机制不受影响）
- parse_fields_response 的错误消息逐字沿用各层原口吻（「判定层/判定条目」
  「核验层/核验条目」），经 SemanticJudge / FieldVerifier 的 _parse_response
  入口验证真实接线
- call_with_retry / pad_prompt / field_text / default_transport 语义
- 两层共享崩溃谷常量（PROMPT_CHAR_FLOOR / PAD_LINE），各层旧别名同对象
"""

from __future__ import annotations

import json

import pytest

from evals._judge_client import (
    PAD_LINE,
    PROMPT_CHAR_FLOOR,
    cache_key,
    call_with_retry,
    default_transport,
    field_text,
    pad_prompt,
)
from evals.score_semantic import JudgeResponseError, SemanticJudge
from evals.verify_gate import FieldVerifier, VerifierUnavailableError

# ---------- 锚定输入与抽离前实算键值（2026-10-03，ticket/review-fixes 前置锚定） ----------

#: 分段带多余键（start_ms/end_ms/extra）：只有 id/speaker/text 进键。
ANCHOR_SEGMENTS = [
    {"id": 1, "speaker": "医生", "start_ms": 0, "end_ms": 10, "text": "孩子怎么不舒服？"},
    {"id": 2, "speaker": "患者", "start_ms": 10, "end_ms": 30, "text": "又吐又泻了三天。",
     "extra": "ignored"},
]
ANCHOR_JUDGE_ITEMS = [
    {"field_key": "chief_complaint", "gold_text": "腹泻伴呕吐", "model_text": "又吐又泻"},
    {"field_key": "physical_examination", "gold_text": None, "model_text": "体温37.8℃"},
]
#: 以下三个键值由抽离前的 evals.score_semantic._cache_key /
#: evals.verify_gate._cache_key 对上述固定输入实算而来，逐字锚定。
JUDGE_V2_ANCHOR_KEY = "4d2f6afb04ad9152053c408e474c6597663742b08fbf927e9738d685cc520b52"
VERIFY_V2_ANCHOR_KEY = "fda0bf42e4c6ad4f1b6dad443c15b4bf90e439b101367991090c56e78b6b5ce7"
VERIFY_V2_ANCHOR_KEY_WITH_ANCHORS = (
    "72d71acd373b233c69ae5db03847b6ef0ae62dd60ac43210a4f348ad7f501406"
)


# ---------- 切片 1：缓存键逐字节锚定（A 硬约束 ①） ----------


def test_cache_key_anchored_to_pre_refactor_values():
    """共享 cache_key(版本, …) 与抽离前逐字节一致；版本参与键（版本隔离）。"""
    assert cache_key(
        "judge-v2", "qwen3.6:35b-a3b", "imcs21-dev-0001",
        ANCHOR_JUDGE_ITEMS, ANCHOR_SEGMENTS,
    ) == JUDGE_V2_ANCHOR_KEY
    assert cache_key(
        "verify-v2", "qwen3.6:35b-a3b", "imcs21-dev-0001",
        ANCHOR_JUDGE_ITEMS, ANCHOR_SEGMENTS,
    ) == VERIFY_V2_ANCHOR_KEY
    assert cache_key(
        "verify-v2", "qwen3:8b", "imcs21-dev-0007",
        [{"field_key": "diagnosis", "model_text": "小儿肺炎",
          "anchor_segment_ids": [1, 2]}],
        ANCHOR_SEGMENTS,
    ) == VERIFY_V2_ANCHOR_KEY_WITH_ANCHORS
    # 版本/模型/样本任一变化都换键（缓存不串版本）
    assert cache_key(
        "judge-v1", "qwen3.6:35b-a3b", "imcs21-dev-0001",
        ANCHOR_JUDGE_ITEMS, ANCHOR_SEGMENTS,
    ) != JUDGE_V2_ANCHOR_KEY


# ---------- 切片 2：fields 信封解析（消息口吻逐字沿用） ----------


def _resp(content: object):
    """仿 ollama ChatResponse：message.content。"""
    return type("Response", (), {"message": type("Message", (), {"content": content})()})()


def judge_fields(*items) -> str:
    return json.dumps({"fields": list(items)}, ensure_ascii=False)


def test_judge_parse_response_message_wording_preserved():
    keys = ["chief_complaint", "diagnosis"]
    hit = {
        "field_key": "chief_complaint", "verdict": "命中", "rationale": "同义改写",
        "gold_entities": [], "model_entities": [], "matched_pairs": [],
        "transcript_grounded": True, "fabrication_severity": "none",
    }
    # 无内容 / 非 JSON / 缺 fields 数组
    with pytest.raises(JudgeResponseError, match="判定层未返回文本内容"):
        SemanticJudge._parse_response(_resp(None), keys)
    with pytest.raises(JudgeResponseError, match="判定层输出不是合法 JSON"):
        SemanticJudge._parse_response(_resp("不是 JSON"), keys)
    with pytest.raises(JudgeResponseError, match="判定层输出缺少 fields 数组"):
        SemanticJudge._parse_response(_resp('{"x": 1}'), keys)
    # 重复条目 / 缺条目
    with pytest.raises(JudgeResponseError, match="字段 chief_complaint 的判定条目重复"):
        SemanticJudge._parse_response(
            _resp(judge_fields(dict(hit), dict(hit))), keys
        )
    with pytest.raises(JudgeResponseError, match="判定层缺条目"):
        SemanticJudge._parse_response(_resp(judge_fields(dict(hit))), keys)
    # 请求外未知条目忽略；合法条目通过（两个请求键 + 一个未知键）
    hit_dx = dict(hit, field_key="diagnosis", transcript_grounded=False,
                  fabrication_severity="major")
    extra = dict(hit, field_key="treatment_plan")
    result = SemanticJudge._parse_response(
        _resp(judge_fields(dict(hit), hit_dx, extra)), keys
    )
    assert set(result) == {"chief_complaint", "diagnosis"}


def test_verifier_parse_response_message_wording_preserved():
    keys = ["chief_complaint", "diagnosis"]
    hit = {
        "field_key": "chief_complaint", "anchor_supported": True,
        "correct_field": True, "rationale": "转写有依据且归属正确",
    }
    with pytest.raises(VerifierUnavailableError, match="核验层未返回文本内容"):
        FieldVerifier._parse_response(_resp("  "), keys)
    with pytest.raises(VerifierUnavailableError, match="核验层输出不是合法 JSON"):
        FieldVerifier._parse_response(_resp("不是 JSON"), keys)
    with pytest.raises(VerifierUnavailableError, match="核验层输出缺少 fields 数组"):
        FieldVerifier._parse_response(_resp("[1, 2]"), keys)
    with pytest.raises(VerifierUnavailableError, match="字段 chief_complaint 的核验条目重复"):
        FieldVerifier._parse_response(
            _resp(judge_fields(dict(hit), dict(hit))), keys
        )
    with pytest.raises(VerifierUnavailableError, match="核验层缺条目"):
        FieldVerifier._parse_response(_resp(judge_fields(dict(hit))), keys)
    extra = dict(hit, field_key="treatment_plan")
    hit_dx = dict(hit, field_key="diagnosis", anchor_supported=False)
    result = FieldVerifier._parse_response(
        _resp(judge_fields(dict(hit), hit_dx, extra)), keys
    )
    assert set(result) == {"chief_complaint", "diagnosis"}


# ---------- 切片 3：重试骨架 / 填充 / 字段文本 / 默认传输 ----------


def test_call_with_retry_returns_success_and_reraises_last():
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 2:
            raise ConnectionError("第一次失败")
        return "ok"

    seen: list[Exception] = []
    assert call_with_retry(flaky, attempts=3, on_error=seen.append) == "ok"
    assert len(attempts) == 2 and len(seen) == 1

    def always_bad():
        raise ValueError("坏响应")

    with pytest.raises(ValueError, match="坏响应"):
        call_with_retry(always_bad, attempts=2, on_error=seen.append)
    assert len(seen) == 3  # 每次失败都经 on_error（记日志/准备修正上下文）


def test_pad_prompt_covers_crash_valley_floor_deterministically():
    base = "【问诊转写】短文本"
    padded = pad_prompt(base, system_len=0)
    assert len(padded) >= PROMPT_CHAR_FLOOR
    assert padded.startswith(base + "\n") and "短文本" in padded  # 不破坏原有内容
    assert set(padded[len(base) + 1:]) <= set(PAD_LINE)  # 填充只由无操作指令行构成
    assert pad_prompt(base, 0) == padded  # 确定性（缓存键稳定的前提）

    long_text = "x" * PROMPT_CHAR_FLOOR
    assert pad_prompt(long_text, 0) == long_text  # 已过下限不填充
    # system 长度参与抵扣：填充保证的是 system+user 总长过下限
    system_len = PROMPT_CHAR_FLOOR - 10
    assert system_len + len(pad_prompt("短", system_len=system_len)) >= PROMPT_CHAR_FLOOR


def test_field_text_extracts_nonempty_text_only():
    assert field_text({"text": "腹泻3天", "anchor_segment_ids": [1]}) == "腹泻3天"
    assert field_text(None) is None
    assert field_text({}) is None
    assert field_text({"text": "  ", "anchor_segment_ids": []}) is None  # 空白=空
    assert field_text({"text": "。", "anchor_segment_ids": []}) is None  # 归一化后空
    assert field_text("裸字符串") is None


def test_default_transport_builds_ollama_client_chat():
    transport = default_transport("http://ollama.test:11434", 1.5)
    assert callable(transport)


# ---------- 切片 4：两层共享崩溃谷常量（旧别名同对象，文档锚点不断） ----------


def test_layers_share_crash_valley_constants_by_alias():
    from evals import score_semantic, verify_gate

    assert score_semantic.JUDGE_PROMPT_CHAR_FLOOR is PROMPT_CHAR_FLOOR
    assert verify_gate.PROMPT_CHAR_FLOOR is PROMPT_CHAR_FLOOR
    assert score_semantic._JUDGE_PAD_LINE is PAD_LINE
    assert verify_gate._PAD_LINE is PAD_LINE
