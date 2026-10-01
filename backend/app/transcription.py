from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

#: 说话人词表（GLOSSARY.md"说话人（Speaker）"条目）：转写分段的全部合法取值。
#: 前端 Speaker union 与 SPEAKER_CLASS 查表以本词表为源，改值须同步。
SPEAKERS: tuple[Speaker, ...] = ("医生", "患者", "其他")

#: 说话人类型：取值即 SPEAKERS。写入边界在真实 ASR 接入处，DB 不加 CHECK 约束。
Speaker = Literal["医生", "患者", "其他"]


@dataclass(frozen=True)
class TranscriptSegment:
    """转写分段：说话人标签 + 起止时间（毫秒）+ 文本。"""

    speaker: Speaker
    start_ms: int
    end_ms: int
    text: str


class Transcriber(Protocol):
    """转写端口：音频文件 → 带说话人标签与起止时间的转写分段列表。

    本票只交付假实现（FakeTranscriber）；后续票在同一端口上替换为
    FunASR 真实现，调用方与 API 不变。
    """

    def transcribe(self, audio_path: Path) -> list[TranscriptSegment]: ...
