"""病历模板（编译期单例，ADR-0007）：字段键、中文名、展示顺序、空值文案的唯一消费入口。

模板内容以 backend/app/contracts/draft.schema.json 为唯一源（ADR-0008）：本模块
在 import 时从契约加载并构建字段描述符（模块级常量即编译期单例——无 DB 表、
无配置文件、无管理界面）。消费方 extraction/pdf_export/fake_extractor/db 只
import 本模块，不再各自手写字段清单。依赖方向（无环）：
contracts（schema 加载）← template ← {extraction, pdf_export, fake_extractor, db}。
"""

from __future__ import annotations

from dataclasses import dataclass

from app.contracts import load_draft_schema


@dataclass(frozen=True)
class FieldDescriptor:
    """模板字段描述符：字段键 + 中文名。"""

    key: str
    label: str


_SCHEMA = load_draft_schema()

#: 通用门诊模板的 8 字段描述符，顺序即契约 x-field-order（门(急)诊病历标准顺序）。
TEMPLATE_FIELDS: tuple[FieldDescriptor, ...] = tuple(
    FieldDescriptor(key=key, label=_SCHEMA["properties"][key]["title"])
    for key in _SCHEMA["x-field-order"]
)

#: 对话未提及（GLOSSARY）字段的统一展示文案。
EMPTY_FIELD_LABEL: str = _SCHEMA["x-empty-field-label"]

#: 病历初稿的 8 个字段键（TEMPLATE_FIELDS 的派生视图，顺序即展示顺序）。
DRAFT_FIELD_KEYS: tuple[str, ...] = tuple(d.key for d in TEMPLATE_FIELDS)
