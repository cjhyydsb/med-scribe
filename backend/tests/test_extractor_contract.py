"""Extractor 端口契约测试：假实现输出必须满足 JSON Schema 契约，且规则确定性可预测。

被测缝：
- Extractor 端口（backend/app/extraction.py）——与 Transcriber 对称的注入端口
- 输出契约（backend/app/contracts/draft.schema.json）
- 假实现（backend/app/fake_extractor.py）
- 锚点有效性循环单一源 missing_anchor_ids（app/extraction.py，票 #38）——
  产品初稿核验（app/service._check_draft）与跑批派生视图（evals.run_dir.
  check_contract）共同消费，两侧不再各抄一份循环
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.contracts import (
    DraftContractError,
    draft_field_labels,
    draft_validation_errors,
    load_draft_schema,
    validate_draft_payload,
)
from app.extraction import (
    DRAFT_FIELD_KEYS,
    Draft,
    TranscriptSegmentWithId,
    missing_anchor_ids,
)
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


# ---------- 锚点有效性循环单一源（票 #38：产品初稿核验与跑批派生共同消费） ----------


def test_missing_anchor_ids_reports_only_violating_fields():
    """逐字段核对：None 字段跳过（对话未提及），全命中的字段不进结果。"""
    anchors_by_field = {
        "chief_complaint": (2,),          # 全命中
        "present_illness": (2, 9),        # 9 不存在
        "past_history": None,             # 对话未提及：跳过
        "diagnosis": (11,),               # 11 不存在
    }
    assert missing_anchor_ids(anchors_by_field, {1, 2, 3}) == {
        "present_illness": [9],
        "diagnosis": [11],
    }


def test_missing_anchor_ids_all_known_gives_empty():
    assert missing_anchor_ids({"chief_complaint": (1, 3)}, {1, 2, 3}) == {}
    assert missing_anchor_ids({}, {1}) == {}


def test_missing_anchor_ids_preserves_occurrence_order_and_duplicates():
    """编号列表保留出现顺序与重复：排序/去重口径属消费方（产品升序去重抛错、
    评测明细随 sorted 呈现），核心不做第二套口径。"""
    assert missing_anchor_ids({"chief_complaint": (9, 2, 9, 8)}, {1, 2, 3}) == {
        "chief_complaint": [9, 9, 8]
    }


def test_anchor_validity_loop_single_source():
    """#38 单一来源守卫：产品初稿核验（app/service._check_draft）与跑批派生
    视图（evals.run_dir.check_contract）都消费 app.extraction.missing_anchor_ids，
    两侧不再各自内联锚点有效性循环（改回内联先红这里）。"""
    backend_root = Path(__file__).resolve().parent.parent
    service_src = (backend_root / "app" / "service.py").read_text(encoding="utf-8")
    run_dir_src = (backend_root / "evals" / "run_dir.py").read_text(encoding="utf-8")
    for name, source in (("app/service.py", service_src), ("evals/run_dir.py", run_dir_src)):
        assert "missing_anchor_ids(" in source, f"{name} 未消费锚点有效性单一源"
    # 历史内联形态不回潮：产品侧集合差、评测侧逐个成员判断
    assert "- known_ids" not in service_src
    assert "not in known_ids" not in run_dir_src
