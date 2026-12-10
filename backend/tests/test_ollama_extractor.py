"""OllamaExtractor 契约测试：mock 传输层，不打真服务器。

被测缝：
- 契约的 Ollama format 视图（$defs/$ref 程序化内联展开，ADR-0008 schema 唯一源）
- backend/app/ollama_extractor.py —— 经既有 Extractor 端口注入的真实实现
- _default_app 的环境变量开关（默认假件，ollama 档配 base_url 与模型名）

测试只测外部行为：mock 传输层返回的响应用真件同路径解析，
断言 Draft 契约、锚点剔除、null 降级与请求参数（prompt/format/temperature）。
"""

from __future__ import annotations

import json

import pytest

from app.contracts import load_draft_schema
from app.extraction import DRAFT_FIELD_KEYS, TranscriptSegmentWithId


def sample_segments() -> list[TranscriptSegmentWithId]:
    """与 FakeTranscriber 示例转写一致的分段（带数据库分段 ID 1..5）。"""
    return [
        TranscriptSegmentWithId(id=1, speaker="医生", start_ms=0, end_ms=4200, text="您好，请坐。今天哪里不舒服？"),
        TranscriptSegmentWithId(id=2, speaker="患者", start_ms=4600, end_ms=9800, text="咳嗽一个星期了，晚上比较厉害，还有点低烧。"),
        TranscriptSegmentWithId(id=3, speaker="医生", start_ms=10200, end_ms=15400, text="咳嗽有痰吗？我量一下体温，再听听肺部。"),
        TranscriptSegmentWithId(id=4, speaker="患者", start_ms=15800, end_ms=19300, text="有一点白痰。昨天在家量体温是 37.8 度。"),
        TranscriptSegmentWithId(id=5, speaker="其他", start_ms=19800, end_ms=21500, text="（背景音：敲门声）"),
    ]


class FakeResponse:
    """仿 ollama 库响应形态：message.content 为 JSON 字符串。"""

    def __init__(self, content: str | None):
        self.message = type("Message", (), {"content": content})()


class RecordingTransport:
    """mock 传输层：记录收到的请求参数，返回预设 content。"""

    def __init__(self, content: str | None):
        self.content = content
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return FakeResponse(self.content)


def model_payload(**overrides) -> dict:
    """一份模型会产出的合法 payload：主诉锚点真实（2、4），其余字段 null。"""
    payload = {key: None for key in DRAFT_FIELD_KEYS}
    payload["chief_complaint"] = {"text": "咳嗽1周，伴低热", "anchor_segment_ids": [2, 4]}
    payload.update(overrides)
    return payload


# ---------- 切片 1：契约 → Ollama format 视图（$defs/$ref 内联展开） ----------


def test_inline_schema_expands_defs_and_refs():
    from app.contracts import inline_schema_refs

    schema = load_draft_schema()
    inlined = inline_schema_refs(schema)

    # 不再含 $defs 与任何 $ref（递归展开）
    assert "$defs" not in inlined
    assert "$ref" not in json.dumps(inlined, ensure_ascii=False)

    # 字段属性与 required 保持原样，字段中文名 description 保留
    assert set(inlined["properties"]) == set(DRAFT_FIELD_KEYS)
    assert inlined["required"] == schema["required"]
    assert inlined["properties"]["chief_complaint"]["description"] == "主诉"

    # 字段值结构等价于原 $defs 展开：null 或 {text, anchor_segment_ids}
    field = inlined["properties"]["chief_complaint"]
    branches = json.dumps(field, ensure_ascii=False)
    assert '"null"' in branches
    assert '"anchor_segment_ids"' in branches
    assert '"text"' in branches

    # 原契约对象不被改动（唯一源保持含 $defs 的规范形态）
    assert "$defs" in schema
    assert "$ref" in json.dumps(schema, ensure_ascii=False)


# ---------- 切片 2：模型响应解析（真件同路径）→ Draft + 锚点校验 ----------


def make_extractor(transport):
    from app.ollama_extractor import OllamaExtractor

    return OllamaExtractor(model="qwen3.6:35b-a3b", base_url="http://ollama.test:11434", transport=transport)


def test_valid_model_output_produces_contract_draft():
    from app.contracts import validate_draft_payload

    transport = RecordingTransport(json.dumps(model_payload(), ensure_ascii=False))
    draft = make_extractor(transport).extract(sample_segments())

    validate_draft_payload(draft.to_payload())
    assert draft.fields["chief_complaint"].text == "咳嗽1周，伴低热"
    assert list(draft.fields["chief_complaint"].anchor_segment_ids) == [2, 4]
    assert draft.fields["past_history"] is None


def test_fabricated_anchor_ids_are_removed():
    # 模型编造 99（输入中不存在）：剔除；字符串数字 "4" 宽松视为 4；重复 2 去重
    transport = RecordingTransport(
        json.dumps(
            model_payload(
                chief_complaint={
                    "text": "咳嗽1周，伴低热",
                    "anchor_segment_ids": [99, 2, "4", 2],
                }
            ),
            ensure_ascii=False,
        )
    )
    extractor = make_extractor(transport)

    draft = extractor.extract(sample_segments())

    assert list(draft.fields["chief_complaint"].anchor_segment_ids) == [2, 4]
    # 只移除了 1 个不实编号，字段仍有真实锚点，不降级
    assert extractor.removed_anchor_id_count == 1
    assert extractor.dropped_anchor_field_count == 0


def test_field_with_only_fabricated_anchors_demotes_to_null_and_counts():
    from app.contracts import validate_draft_payload

    transport = RecordingTransport(
        json.dumps(
            model_payload(
                diagnosis={"text": "急性支气管炎", "anchor_segment_ids": [777, 888]},
                allergy_history={"text": "青霉素过敏", "anchor_segment_ids": [99]},
            ),
            ensure_ascii=False,
        )
    )
    extractor = make_extractor(transport)

    draft = extractor.extract(sample_segments())

    # 锚点全被剔除 → 字段降为 null（不得保留无锚点的编造文本，ADR-0004）
    assert draft.fields["diagnosis"] is None
    assert draft.fields["allergy_history"] is None
    validate_draft_payload(draft.to_payload())
    assert extractor.dropped_anchor_field_count == 2
    assert extractor.removed_anchor_id_count == 3


def test_empty_segments_return_empty_draft_without_model_call():
    transport = RecordingTransport(json.dumps(model_payload(), ensure_ascii=False))
    extractor = make_extractor(transport)

    draft = extractor.extract([])

    assert draft.to_payload() == {key: None for key in DRAFT_FIELD_KEYS}
    assert transport.calls == []


def test_non_json_content_raises_meaningful_error():
    transport = RecordingTransport("哎呀，我忘了输出 JSON")
    extractor = make_extractor(transport)

    with pytest.raises(Exception, match="初稿"):
        extractor.extract(sample_segments())


def test_empty_field_text_raises_contract_error():
    transport = RecordingTransport(
        json.dumps(model_payload(chief_complaint={"text": "", "anchor_segment_ids": [2]}), ensure_ascii=False)
    )
    extractor = make_extractor(transport)

    with pytest.raises(Exception):
        extractor.extract(sample_segments())


# ---------- 切片 3：请求参数——prompt 形态 / format / temperature ----------


def test_request_carries_prompt_schema_format_and_temperature():
    from app.contracts import load_ollama_format_schema

    transport = RecordingTransport(json.dumps(model_payload(), ensure_ascii=False))
    extractor = make_extractor(transport)
    extractor.extract(sample_segments())

    assert len(transport.calls) == 1
    kwargs = transport.calls[0]
    assert kwargs["model"] == "qwen3.6:35b-a3b"

    # system：规则 + schema 作为文本进 prompt（官方建议双保险）
    system = kwargs["messages"][0]["content"]
    assert kwargs["messages"][0]["role"] == "system"
    assert "只依据转写内容" in system and "null" in system
    assert "anchor_segment_ids" in system and "JSON Schema" in system
    assert "禁止" in system and "编造" in system

    # user：带编号分段列表，模型可回填锚点 id
    user = kwargs["messages"][1]["content"]
    assert kwargs["messages"][1]["role"] == "user"
    assert "[1] 医生: 您好，请坐。今天哪里不舒服？" in user
    assert "[2] 患者: 咳嗽一个星期了，晚上比较厉害，还有点低烧。" in user
    assert "[5] 其他: （背景音：敲门声）" in user

    # format：契约的内联展开视图（与 contracts 模块同源，非手抄）
    assert kwargs["format"] == load_ollama_format_schema()
    assert "$ref" not in json.dumps(kwargs["format"], ensure_ascii=False)

    # options：抽取任务 temperature 0
    assert kwargs["options"] == {"temperature": 0}

    # think 键决策（ADR-0006 附注 2026-10-02 实测修正）：请求不携带 think 键——
    # 思考走 message.thinking 独立字段，grammar 约束保证 content 仍是合法 JSON
    assert "think" not in kwargs


# ---------- 切片 4：产品入口环境变量开关（默认假件，行为与现状一致） ----------


def test_default_extractor_is_fake_when_unset(monkeypatch):
    from app.fake_extractor import FakeExtractor
    from app.main import _default_extractor

    monkeypatch.delenv("EXTRACTION_IMPL", raising=False)
    assert isinstance(_default_extractor(), FakeExtractor)


def test_default_extractor_fake_by_explicit_value(monkeypatch):
    from app.fake_extractor import FakeExtractor
    from app.main import _default_extractor

    monkeypatch.setenv("EXTRACTION_IMPL", "fake")
    assert isinstance(_default_extractor(), FakeExtractor)


def test_default_extractor_ollama_tier_reads_base_url_and_model(monkeypatch, local_metadata):
    from app.main import _default_extractor
    from app.ollama_extractor import OllamaExtractor

    monkeypatch.setenv("EXTRACTION_IMPL", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.2:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:8b")

    extractor = _default_extractor()

    assert isinstance(extractor, OllamaExtractor)
    assert extractor._model == "qwen3:8b"
    assert extractor._base_url == "http://127.0.0.2:11434"


def test_default_extractor_rejects_unknown_impl(monkeypatch):
    from app.main import _default_extractor

    monkeypatch.setenv("EXTRACTION_IMPL", "gpt-9999")
    with pytest.raises(RuntimeError, match="EXTRACTION_IMPL"):
        _default_extractor()
