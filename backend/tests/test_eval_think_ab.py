"""think A/B 验证载具测试(#19):mock 传输层,不打真服务器。

被测缝:evals/think_ab.py —— 在 OllamaExtractor 真实请求形态之上,仅变换单一
think 维度的臂位包装(组合A对照 / think=False / /no_think 软开关),以及单臂
执行器 run_arm 的结局分类(ok / timeout / error)与证据采集。
"""

from __future__ import annotations

import json

from app.extraction import DRAFT_FIELD_KEYS, TranscriptSegmentWithId
from evals.think_ab import ArmTransport, response_stats, run_arm


def sample_segments() -> list[TranscriptSegmentWithId]:
    return [
        TranscriptSegmentWithId(id=1, speaker="医生", start_ms=0, end_ms=1000, text="哪里不舒服？"),
        TranscriptSegmentWithId(id=2, speaker="患者", start_ms=1000, end_ms=4000, text="咳嗽一周了。"),
    ]


def model_payload() -> dict:
    payload = {key: None for key in DRAFT_FIELD_KEYS}
    payload["chief_complaint"] = {"text": "咳嗽1周", "anchor_segment_ids": [2]}
    return payload


class FakeResponse:
    """仿 ollama 库响应形态:content/thinking 与耗时计数字段均可缺省。"""

    def __init__(self, content: str, thinking: str | None = None, **counters):
        self.message = type(
            "Message", (), {"content": content, "thinking": thinking}
        )()
        for key, value in counters.items():
            setattr(self, key, value)


class RecordingTransport:
    """mock 内层传输:记录改动后的请求参数,返回预设响应。"""

    def __init__(self, response=None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


def base_kwargs() -> dict:
    """OllamaExtractor 发出的请求形态(组合A:不带 think 键)。"""
    return {
        "model": "qwen3:8b",
        "messages": [
            {"role": "system", "content": "你是病历抽取引擎……输出 JSON Schema 如下:{…}"},
            {"role": "user", "content": "[1] 医生: 哪里不舒服？\n[2] 患者: 咳嗽一周了。"},
        ],
        "format": {"type": "object"},
        "options": {"temperature": 0},
    }


# ---------- 切片 1:臂位包装——单一维度的变换,其余逐字不动 ----------


def test_control_arm_passes_request_through_unchanged():
    inner = RecordingTransport(FakeResponse("{}"))
    original = base_kwargs()
    transport = ArmTransport("control", inner)

    transport(**base_kwargs())

    assert len(inner.calls) == 1
    assert inner.calls[0] == original  # 与组合 A 逐字一致:无 think 键、prompt 未动
    assert "think" not in inner.calls[0]
    assert transport.last_response is inner.response


def test_think_false_arm_adds_only_think_key():
    inner = RecordingTransport(FakeResponse("{}"))
    transport = ArmTransport("think_false", inner)

    transport(**base_kwargs())

    sent = inner.calls[0]
    assert sent["think"] is False
    without_think = {key: value for key, value in sent.items() if key != "think"}
    assert without_think == base_kwargs()  # 除新增 think=False 外逐字一致


def test_no_think_soft_appends_switch_to_system_only():
    inner = RecordingTransport(FakeResponse("{}"))
    transport = ArmTransport("no_think_soft", inner)

    kwargs = base_kwargs()
    transport(**kwargs)

    sent = inner.calls[0]
    assert "think" not in sent
    assert sent["messages"][0]["content"].endswith("\n/no_think")
    assert sent["messages"][0]["content"] == base_kwargs()["messages"][0]["content"] + "\n/no_think"
    assert sent["messages"][1] == base_kwargs()["messages"][1]  # user 分段不动
    # 外部传入的 kwargs 不被原地污染
    assert kwargs == base_kwargs()


# ---------- 切片 2:run_arm——结局分类与证据采集 ----------


def ok_transport(**overrides) -> RecordingTransport:
    counters = {"prompt_eval_count": 100, "eval_count": 42, "eval_duration": 123456789}
    counters.update(overrides)
    return RecordingTransport(
        FakeResponse(
            json.dumps(model_payload(), ensure_ascii=False),
            thinking="先想一下……",
            **counters,
        )
    )


def test_run_arm_ok_collects_stats_and_draft_summary():
    inner = ok_transport()

    product = run_arm(
        arm="control", segments=sample_segments(), model="qwen3:8b", transport=inner
    )

    assert product["outcome"] == "ok"
    assert product["error"] is None
    assert product["extract_ms"] > 0
    stats = product["response_stats"]
    assert stats["content_chars"] == len(json.dumps(model_payload(), ensure_ascii=False))
    assert stats["thinking_chars"] == len("先想一下……")
    assert stats["thinking_present"] is True
    assert stats["eval_count"] == 42
    assert stats["prompt_eval_count"] == 100
    assert product["draft_summary"] == {"nonempty": 1, "null": 7}
    assert product["draft_payload"]["chief_complaint"]["text"] == "咳嗽1周"
    assert product["request"]["arm"] == "control"  # 留档实际发出的请求参数
    assert "think" not in product["request"]["kwargs"]


def test_run_arm_timeout_is_classified_not_raised():
    class ReadTimeout(Exception):
        pass

    inner = RecordingTransport(error=ReadTimeout("读超时"))

    product = run_arm(
        arm="think_false", segments=sample_segments(), model="qwen3:8b", transport=inner
    )

    assert product["outcome"] == "timeout"
    assert "读超时" in product["error"]
    assert product["draft_payload"] is None and product["draft_summary"] is None
    assert product["response_stats"] is None


def test_run_arm_other_error_is_classified_not_raised():
    inner = RecordingTransport(error=ValueError("连接被重置"))

    product = run_arm(
        arm="no_think_soft", segments=sample_segments(), model="qwen3:8b", transport=inner
    )

    assert product["outcome"] == "error"
    assert "连接被重置" in product["error"]


def test_run_arm_non_json_content_is_error_with_evidence_kept():
    inner = RecordingTransport(FakeResponse("哎呀，忘了输出 JSON", thinking="……"))

    product = run_arm(
        arm="think_false", segments=sample_segments(), model="qwen3:8b", transport=inner
    )

    # think=False + format 组合 bug 的形态之一:content 不再是合法 JSON
    assert product["outcome"] == "error"
    assert product["response_stats"]["content_chars"] == len("哎呀，忘了输出 JSON")
    assert product["response_stats"]["thinking_present"] is True


# ---------- 切片 3:响应统计的防御式取值 ----------


def test_response_stats_defaults_to_none_on_sparse_response():
    sparse = FakeResponse("{}")  # 仅 message.content,无 thinking / 计数字段

    stats = response_stats(sparse)

    assert stats == {
        "content_chars": 2,
        "thinking_chars": None,
        "thinking_present": False,
        "prompt_eval_count": None,
        "prompt_eval_duration": None,
        "eval_count": None,
        "eval_duration": None,
        "total_duration": None,
    }


# ---------- 切片 4:失控判定的兜底——耗时贴近上限即 timeout ----------


def test_run_arm_elapsed_at_cap_classifies_as_timeout(tmp_path):
    import time

    class SlowReset(Exception):
        pass

    def slow_reset_transport(**kwargs):
        time.sleep(0.05)  # 非 Timeout 异常,但耗时 ≥ 95% 上限(0.05s)
        raise SlowReset("连接被重置")

    product = run_arm(
        arm="control",
        segments=sample_segments(),
        model="qwen3:8b",
        transport=slow_reset_transport,
        timeout_s=0.05,
    )

    # 失控浮出形态可能是连接重置而非 ReadTimeout:以耗时贴近客户端上限兜底判 timeout
    assert product["outcome"] == "timeout"


# ---------- 切片 5:剧本加载与 CLI 装配 ----------


def test_load_script_segments_assigns_sequential_ids(tmp_path):
    from evals.think_ab import load_script_segments

    script = tmp_path / "s1.json"
    script.write_text(
        json.dumps(
            {"id": "s1", "segments": [{"speaker": "医生", "text": "哪里不舒服？"}]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    sample_id, segments = load_script_segments(script)

    assert sample_id == "s1"
    assert [seg.id for seg in segments] == [1]
    assert segments[0].speaker == "医生" and segments[0].text == "哪里不舒服？"

    no_id = tmp_path / "no-id.json"
    no_id.write_text(json.dumps({"segments": []}), encoding="utf-8")
    assert load_script_segments(no_id)[0] == "no-id"  # 缺 id 回退文件名


def test_main_writes_artifact_and_prints_summary(tmp_path, monkeypatch, capsys):
    import evals.think_ab as think_ab

    script = tmp_path / "s1.json"
    script.write_text(
        json.dumps({"id": "s1", "segments": [{"speaker": "医生", "text": "哪里不舒服？"}]}, ensure_ascii=False),
        encoding="utf-8",
    )
    stub = {"arm": "control", "outcome": "ok", "error": None, "extract_ms": 1.0,
            "response_stats": None, "draft_summary": {"nonempty": 1, "null": 7}}
    monkeypatch.setattr(think_ab, "run_arm", lambda **kwargs: stub)

    think_ab.main(
        ["--arm", "control", "--model", "qwen3:8b", "--script", str(script),
         "--out", str(tmp_path / "ab"), "--timeout", "1"]
    )

    artifact = next((tmp_path / "ab").glob("*/control.json"))
    product = json.loads(artifact.read_text(encoding="utf-8"))
    assert product["sample_id"] == "s1" and product["arm"] == "control"
    assert "产物" in capsys.readouterr().out
