from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class TranscriptSegment:
    """转写分段：说话人标签 + 起止时间（毫秒）+ 文本。"""

    speaker: str  # 说话人：医生 / 患者 / 其他
    start_ms: int
    end_ms: int
    text: str


class Transcriber(Protocol):
    """转写端口：音频文件 → 带说话人标签与起止时间的转写分段列表。

    本票只交付假实现（FakeTranscriber）；后续票在同一端口上替换为
    FunASR 真实现，调用方与 API 不变。
    """

    def transcribe(self, audio_path: Path) -> list[TranscriptSegment]: ...
