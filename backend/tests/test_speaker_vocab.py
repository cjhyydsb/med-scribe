"""说话人词表契约测试：SPEAKERS 常量与 Speaker Literal 是说话人取值的唯一源。

被测缝：
- 说话人词表（backend/app/transcription.py 的 SPEAKERS / Speaker）
- 两处分段类型的 speaker 字段（TranscriptSegment / TranscriptSegmentWithId）

期望值独立来源：GLOSSARY.md"说话人（Speaker）"条目——取值：医生 / 患者 / 其他。
前端 SPEAKER_CLASS 查表（Record<Speaker, string>）与 CSS 类名以本词表为源，改值须同步。
"""

from __future__ import annotations

from typing import get_args, get_type_hints

from app.extraction import TranscriptSegmentWithId
from app.transcription import SPEAKERS, Speaker, TranscriptSegment

#: 期望词表（来自 GLOSSARY.md，非从实现复读）。
EXPECTED_SPEAKERS = ("医生", "患者", "其他")


def test_speakers_constant_pins_glossary_values():
    assert SPEAKERS == EXPECTED_SPEAKERS


def test_speaker_literal_matches_constant():
    assert get_args(Speaker) == EXPECTED_SPEAKERS


def test_both_segment_types_annotate_speaker_with_literal():
    assert get_type_hints(TranscriptSegment)["speaker"] == Speaker
    assert get_type_hints(TranscriptSegmentWithId)["speaker"] == Speaker
