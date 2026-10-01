"""Extractor 端口契约测试：假实现输出必须满足 JSON Schema 契约，且规则确定性可预测。

被测缝：
- Extractor 端口（backend/app/extraction.py）——与 Transcriber 对称的注入端口
- 输出契约（backend/app/contracts/draft.schema.json）
- 假实现（backend/app/fake_extractor.py）
"""

from __future__ import annotations

import pytest

from app.contracts import DraftContractError, load_draft_schema, validate_draft_payload
from app.extraction import DRAFT_FIELD_KEYS, Draft, TranscriptSegmentWithId
from app.fake_extractor import FakeExtractor


def sample_segments() -> list[TranscriptSegmentWithId]:
    """与 FakeTranscriber 示例转写一致的分段（带数据库分段 ID 1..5）。"""
    return [
        TranscriptSegmentWithId(id=1, speaker="医生", start_ms=0, end_ms=4200, text="您好，请坐。今天哪里不舒服？"),
        TranscriptSegmentWithId(id=2, speaker="患者", start_ms=4600, end_ms=9800, text="咳嗽一个星期了，晚上比较厉害，还有点低烧。"),
        TranscriptSegmentWithId(id=3, speaker="医生", start_ms=10200, end_ms=15400, text="咳嗽有痰吗？我量一下体温，再听听肺部。"),
        TranscriptSegmentWithId(id=4, speaker="患者", start_ms=15800, end_ms=19300, text="有一点白痰。昨天在家量体温是 37.8 度。"),
        TranscriptSegmentWithId(id=5, speaker="其他", start_ms=19800, end_ms=21500, text="（背景音：敲门声）"),
    ]


#: 门(急)诊病历标准顺序的 8 字段（期望值独立手写自病历模板定义，非代码派生）。
#: 本钉子守"契约文件被手改坏"（ADR-0008：title/x-field-order/x-empty-field-label
#: 是模板的唯一源）；"构建逻辑读漏"由 test_template.py 分工守护。
_EXPECTED_FIELDS: tuple[tuple[str, str], ...] = (
    ("chief_complaint", "主诉"),
    ("present_illness", "现病史"),
    ("past_history", "既往史"),
    ("allergy_history", "过敏史"),
    ("physical_examination", "查体"),
    ("auxiliary_examination", "辅助检查"),
    ("diagnosis", "诊断"),
    ("treatment_plan", "处理意见"),
)


def test_schema_pins_eight_medical_record_fields():
    schema = load_draft_schema()

    assert schema["type"] == "object"
    assert set(schema["required"]) == set(DRAFT_FIELD_KEYS)
    assert set(schema["properties"]) == set(DRAFT_FIELD_KEYS)
    # 中文名（模板标签）钉在每字段 title 上
    for key, label in _EXPECTED_FIELDS:
        assert schema["properties"][key]["title"] == label
    # 展示顺序钉 x-field-order：按序断言而非集合比较，顺序错乱必须红
    assert schema["x-field-order"] == [key for key, _ in _EXPECTED_FIELDS]
    # 空值文案（GLOSSARY"对话未提及"）钉在 x-empty-field-label
    assert schema["x-empty-field-label"] == "对话未提及"


def test_schema_allows_null_for_unmentioned_field():
    schema = load_draft_schema()

    validate_draft_payload({key: None for key in DRAFT_FIELD_KEYS})


def test_schema_rejects_missing_and_malformed_fields():
    with pytest.raises(DraftContractError):
        validate_draft_payload({key: None for key in DRAFT_FIELD_KEYS if key != "chief_complaint"})

    payload = {key: None for key in DRAFT_FIELD_KEYS}
    payload["chief_complaint"] = {"text": "咳嗽1周", "anchor_segment_ids": []}  # 空锚点非法
    with pytest.raises(DraftContractError):
        validate_draft_payload(payload)

    payload["chief_complaint"] = {"text": "", "anchor_segment_ids": [1]}  # 空文本非法
    with pytest.raises(DraftContractError):
        validate_draft_payload(payload)

    payload["chief_complaint"] = "咳嗽1周"  # 裸字符串非法：必须带锚点
    with pytest.raises(DraftContractError):
        validate_draft_payload(payload)


def test_fake_extractor_output_validates_against_contract():
    draft = FakeExtractor().extract(sample_segments())

    validate_draft_payload(draft.to_payload())


def test_fake_extractor_follows_deterministic_keyword_rules():
    draft = FakeExtractor().extract(sample_segments())

    # 期望值由假实现规则独立推得：患者主诉/现病史、医生查体可抽取；其余对话未提及
    assert draft.fields["chief_complaint"] is not None
    assert draft.fields["chief_complaint"].text == "咳嗽1周，伴低热"
    assert list(draft.fields["chief_complaint"].anchor_segment_ids) == [2]
    assert draft.fields["present_illness"] is not None
    assert list(draft.fields["present_illness"].anchor_segment_ids) == [2, 4]
    assert draft.fields["physical_examination"] is not None
    assert list(draft.fields["physical_examination"].anchor_segment_ids) == [3]
    # ADR-0004：对话未提及的字段一律为空，不得编造
    assert draft.fields["past_history"] is None
    assert draft.fields["allergy_history"] is None
    assert draft.fields["auxiliary_examination"] is None
    assert draft.fields["diagnosis"] is None
    assert draft.fields["treatment_plan"] is None


def test_fake_extractor_all_fields_empty_for_unrelated_transcript():
    segments = [
        TranscriptSegmentWithId(id=7, speaker="患者", start_ms=0, end_ms=3000, text="谢谢医生。"),
        TranscriptSegmentWithId(id=8, speaker="其他", start_ms=3200, end_ms=4000, text="（背景音）"),
    ]

    draft = FakeExtractor().extract(segments)

    validate_draft_payload(draft.to_payload())
    assert all(draft.fields[key] is None for key in DRAFT_FIELD_KEYS)
