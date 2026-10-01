from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from app.transcription import Speaker

#: 病历初稿的 8 个字段键（顺序即表单展示顺序）。
#: 对应中文名：主诉/现病史/既往史/过敏史/查体/辅助检查/诊断/处理意见。
DRAFT_FIELD_KEYS: tuple[str, ...] = (
    "chief_complaint",
    "present_illness",
    "past_history",
    "allergy_history",
    "physical_examination",
    "auxiliary_examination",
    "diagnosis",
    "treatment_plan",
)


@dataclass(frozen=True)
class TranscriptSegmentWithId:
    """带数据库分段 ID 的转写分段：Extractor 的输入单位。"""

    id: int
    speaker: Speaker
    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True)
class DraftFieldValue:
    """初稿字段值：字段文本 + 锚点（支持该值的转写分段 ID 列表）。"""

    text: str
    anchor_segment_ids: tuple[int, ...]

    def to_payload(self) -> dict:
        return {"text": self.text, "anchor_segment_ids": list(self.anchor_segment_ids)}


@dataclass(frozen=True)
class Draft:
    """病历初稿：8 字段值；对话未提及的字段为 None（ADR-0004，不得编造）。"""

    fields: dict[str, DraftFieldValue | None]

    def __post_init__(self) -> None:
        if set(self.fields) != set(DRAFT_FIELD_KEYS):
            raise ValueError(f"初稿字段键不完整，应为 {DRAFT_FIELD_KEYS}")

    @classmethod
    def empty(cls) -> Draft:
        return cls({key: None for key in DRAFT_FIELD_KEYS})

    def to_payload(self) -> dict:
        """契约序列化形态：{字段键: {text, anchor_segment_ids} | null}。"""
        return {
            key: value.to_payload() if value is not None else None
            for key, value in self.fields.items()
        }


class Extractor(Protocol):
    """抽取端口：转写分段列表 → 病历初稿（8 字段值 + 锚点）。

    与 Transcriber 端口对称，经 create_app 注入。本票只交付假实现
    （FakeExtractor）；真实 LLM 抽取（Ollama）在后续票替换同一端口，
    输出必须满足 backend/app/contracts/draft.schema.json 契约。
    """

    def extract(self, segments: list[TranscriptSegmentWithId]) -> Draft: ...
