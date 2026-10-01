from __future__ import annotations

from pathlib import Path

from app.transcription import TranscriptSegment


class FakeTranscriber:
    """假 Transcriber：不读音频内容，固定返回一段问诊示例转写。

    用于行走骨架联调与测试；后续票替换为 FunASR 真实现。
    """

    SAMPLE_SEGMENTS: list[TranscriptSegment] = [
        TranscriptSegment(speaker="医生", start_ms=0, end_ms=4200, text="您好，请坐。今天哪里不舒服？"),
        TranscriptSegment(speaker="患者", start_ms=4600, end_ms=9800, text="咳嗽一个星期了，晚上比较厉害，还有点低烧。"),
        TranscriptSegment(speaker="医生", start_ms=10200, end_ms=15400, text="咳嗽有痰吗？我量一下体温，再听听肺部。"),
        TranscriptSegment(speaker="患者", start_ms=15800, end_ms=19300, text="有一点白痰。昨天在家量体温是 37.8 度。"),
        TranscriptSegment(speaker="其他", start_ms=19800, end_ms=21500, text="（背景音：敲门声）"),
    ]

    def transcribe(self, audio_path: Path) -> list[TranscriptSegment]:
        return list(self.SAMPLE_SEGMENTS)
