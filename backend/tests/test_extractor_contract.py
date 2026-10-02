"""Extractor 端口契约测试：假实现输出必须满足 JSON Schema 契约，且规则确定性可预测。

被测缝：
- Extractor 端口（backend/app/extraction.py）——与 Transcriber 对称的注入端口
- 输出契约（backend/app/contracts/draft.schema.json）
- 假实现（backend/app/fake_extractor.py）
"""

from __future__ import annotations

import pytest

from app.contracts import (
    DraftContractError,
    draft_field_labels,
    draft_validation_errors,
    load_draft_schema,
    validate_draft_payload,
)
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


def test_schema_pins_eight_medical_record_fields():
    schema = load_draft_schema()

    assert schema["type"] == "object"
    assert set(schema["required"]) == set(DRAFT_FIELD_KEYS)
    assert set(schema["properties"]) == set(DRAFT_FIELD_KEYS)


def test_draft_field_labels_derive_chinese_names_from_schema():
    """字段中文名唯一源：契约 schema 字段 description 的派生视图（ADR-0008）。"""
    assert draft_field_labels() == {
        "chief_complaint": "主诉",
        "present_illness": "现病史",
        "past_history": "既往史",
        "allergy_history": "过敏史",
        "physical_examination": "查体",
        "auxiliary_examination": "辅助检查",
        "diagnosis": "诊断",
        "treatment_plan": "处理意见",
    }
    assert set(draft_field_labels()) == set(DRAFT_FIELD_KEYS)


def test_draft_field_labels_fail_fast_when_description_missing(monkeypatch):
    """契约字段缺 description（中文名唯一源漂移）→ 直接抛错，不静默回退手抄映射。"""
    from app import contracts

    monkeypatch.setattr(
        contracts, "load_draft_schema", lambda: {"properties": {"chief_complaint": {}}}
    )
    contracts.draft_field_labels.cache_clear()
    try:
        with pytest.raises(DraftContractError, match="description"):
            draft_field_labels()
    finally:
        contracts.draft_field_labels.cache_clear()  # 还原缓存，避免污染其他测试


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


# ---------- 评测 harness 用的错误明细函数 ----------


def test_draft_validation_errors_empty_for_valid_payload():
    payload = {key: None for key in DRAFT_FIELD_KEYS}
    payload["chief_complaint"] = {"text": "咳嗽1周", "anchor_segment_ids": [2]}

    assert draft_validation_errors(payload) == []


def test_draft_validation_errors_lists_every_violation_with_field_path():
    # 缺 diagnosis、主诉字段值非法（oneOf 分支不合法，text/锚点两处问题合并为一条）
    payload = {key: None for key in DRAFT_FIELD_KEYS if key != "diagnosis"}
    payload["chief_complaint"] = {"text": "", "anchor_segment_ids": []}

    errors = draft_validation_errors(payload)

    assert len(errors) == 2
    assert "diagnosis" in errors[0]
    assert "chief_complaint" in errors[1]


def test_draft_validation_errors_feeds_validate_draft_payload():
    # validate_draft_payload 与明细函数同源：非空即抛错，消息取前五条拼接
    payload = {key: None for key in DRAFT_FIELD_KEYS if key != "diagnosis"}

    with pytest.raises(DraftContractError, match="diagnosis"):
        validate_draft_payload(payload)
    assert len(draft_validation_errors(payload)) == 1
