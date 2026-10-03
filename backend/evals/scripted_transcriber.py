"""剧本 Transcriber：按音频文件名 stem 在剧本目录查找剧本，返回说话人分段。

评测载具（IMCS-21 只有文本对话、没有音频）：采样器把每条对话写成剧本
<stem>.json，占位音频命名为 <stem>.<ext> 上传，本转写器挂产品 Transcriber
端口，按收到的音频路径 stem 查剧本并返回 TranscriptSegment 列表。

产品上传路径默认把上传音频改名为 <问诊id>.<ext>（防路径注入），因此走
HTTP 上传的评测请用 evals.eval_app.create_eval_app 装配（注入「保留原始
文件名」命名策略，音频按 stem 落盘供本转写器查剧本）。
"""

from __future__ import annotations

import json
from pathlib import Path

from app.transcription import TranscriptSegment

#: 说话人归一：IMCS-21 的 speaker 取值为 医生/患者，与项目词表一致直通；
#: 超出词表的值（防御）归入"其他"（GLOSSARY：说话人取值 医生/患者/其他）。
_SPEAKER_MAP = {"医生": "医生", "患者": "患者"}

#: 时间合成：每 100 个字符对应 1 秒，最短 1 秒；首段从 0 起、顺序累计。
_MS_PER_CHAR = 100
_MIN_DURATION_MS = 1000


class ScriptedTranscriber:
    """剧本转写器：transcribe(audio_path) 按文件名 stem 查剧本目录。"""

    def __init__(self, scripts_dir: Path) -> None:
        self._scripts_dir = Path(scripts_dir)

    def transcribe(self, audio_path: Path) -> list[TranscriptSegment]:
        stem = Path(audio_path).stem
        script_path = self._scripts_dir / f"{stem}.json"
        if not script_path.is_file():
            raise FileNotFoundError(
                f"剧本不存在：音频「{Path(audio_path).name}」对应的剧本 "
                f"{script_path} 未找到。请先在 backend/ 下运行 "
                "`.venv/bin/python -m evals.sample` 生成剧本，并确认上传音频"
                "文件名（去扩展名）与剧本文件名一致"
            )
        script = json.loads(script_path.read_text(encoding="utf-8"))
        segments = script.get("segments")
        if not isinstance(segments, list):
            raise ValueError(f"剧本格式不合法：{script_path} 缺少 segments 列表")
        return self._to_segments(segments)

    @staticmethod
    def _to_segments(script_segments: list[dict]) -> list[TranscriptSegment]:
        """剧本分段 → 转写分段：说话人归一，起止毫秒按顺序合成。"""
        result: list[TranscriptSegment] = []
        cursor_ms = 0
        for item in script_segments:
            text = item["text"]
            duration_ms = max(_MIN_DURATION_MS, len(text) * _MS_PER_CHAR)
            result.append(
                TranscriptSegment(
                    speaker=_SPEAKER_MAP.get(item["speaker"], "其他"),
                    start_ms=cursor_ms,
                    end_ms=cursor_ms + duration_ms,
                    text=text,
                )
            )
            cursor_ms += duration_ms
        return result
