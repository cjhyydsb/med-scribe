"""模板 module 测试：从契约构建的字段描述符与派生视图（ADR-0007 / ADR-0008）。

被测缝：
- 模板 module（backend/app/template.py）——extraction/pdf_export/fake_extractor/db
  的公共上游：字段键、中文名、展示顺序、空值文案的唯一消费入口

与 test_extractor_contract.py 的 schema pin 分工：pin 守"契约文件被手改坏"
（钉死 title/x-field-order/x-empty-field-label 的内容），本测试守"构建逻辑读漏"
（模板 module 必须把这些键全部读进来）。期望值为独立手写的模板定义，
非从契约或模块派生，两边独立才可能红。
"""

from __future__ import annotations

from app.template import (
    DRAFT_FIELD_KEYS,
    EMPTY_FIELD_LABEL,
    TEMPLATE_FIELDS,
    FieldDescriptor,
)

#: 门(急)诊病历标准顺序的 8 字段（独立手写，与 test_extractor_contract 的
#: _EXPECTED_FIELDS 同源：病历模板定义本身）。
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


def test_template_fields_eight_items_keys_labels_and_order():
    assert len(TEMPLATE_FIELDS) == 8
    assert [(f.key, f.label) for f in TEMPLATE_FIELDS] == [
        (key, label) for key, label in _EXPECTED_FIELDS
    ]
    assert all(type(f) is FieldDescriptor for f in TEMPLATE_FIELDS)


def test_draft_field_keys_is_derived_view_of_descriptors():
    assert DRAFT_FIELD_KEYS == tuple(key for key, _ in _EXPECTED_FIELDS)
    assert DRAFT_FIELD_KEYS == tuple(d.key for d in TEMPLATE_FIELDS)


def test_empty_field_label_is_unmentioned_wording():
    assert EMPTY_FIELD_LABEL == "对话未提及"
