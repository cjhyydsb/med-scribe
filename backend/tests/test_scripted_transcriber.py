"""剧本 Transcriber（评测载具）单元测试。

剧本文件格式（采样器产出，与 ScriptedTranscriber 约定）：
{"id": ..., "source_id": ..., "disease": ..., "segments": [{"speaker": "医生", "text": "..."}]}
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.scripted_transcriber import ScriptedTranscriber


def write_script(scripts_dir: Path, name: str, segments: list[dict], **extra) -> Path:
    scripts_dir.mkdir(parents=True, exist_ok=True)
    payload = {"id": name, "segments": segments, **extra}
    path = scripts_dir / f"{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def test_transcribe_returns_script_segments_in_order(tmp_path):
    write_script(
        tmp_path,
        "样本",
        [
            {"speaker": "医生", "text": "你好，哪里不舒服？"},
            {"speaker": "患者", "text": "咳嗽一个星期了。"},
            {"speaker": "医生", "text": "有痰吗？"},
        ],
    )
    transcriber = ScriptedTranscriber(tmp_path)

    segments = transcriber.transcribe(tmp_path / "样本.wav")

    assert [(s.speaker, s.text) for s in segments] == [
        ("医生", "你好，哪里不舒服？"),
        ("患者", "咳嗽一个星期了。"),
        ("医生", "有痰吗？"),
    ]


def test_transcribe_synthesizes_sequential_monotonic_times(tmp_path):
    """剧本不含时间信息，转写器按顺序合成起止毫秒（首段从 0 起，单调不减）。"""
    write_script(
        tmp_path,
        "样本",
        [
            {"speaker": "医生", "text": "问句"},
            {"speaker": "患者", "text": "一句比较长的回答，用来拉开与上一段的时长。"},
        ],
    )
    transcriber = ScriptedTranscriber(tmp_path)

    segments = transcriber.transcribe(tmp_path / "样本.m4a")

    assert segments[0].start_ms == 0
    assert all(s.start_ms <= s.end_ms for s in segments)
    assert all(a.end_ms <= b.start_ms for a, b in zip(segments, segments[1:]))
    # 时长与文本长度挂钩：长句分段时长大于短句
    assert segments[1].end_ms - segments[1].start_ms > segments[0].end_ms - segments[0].start_ms


def test_transcribe_maps_speakers_to_glossary_domain(tmp_path):
    """医生/患者直通；超出词表的说话人（防御）归入"其他"。"""
    write_script(
        tmp_path,
        "样本",
        [
            {"speaker": "医生", "text": "问"},
            {"speaker": "患者", "text": "答"},
            {"speaker": "家属", "text": "补充"},
        ],
    )
    transcriber = ScriptedTranscriber(tmp_path)

    segments = transcriber.transcribe(tmp_path / "样本.wav")

    assert [s.speaker for s in segments] == ["医生", "患者", "其他"]


def test_transcribe_missing_script_raises_clear_error(tmp_path):
    transcriber = ScriptedTranscriber(tmp_path)

    with pytest.raises(FileNotFoundError) as exc_info:
        transcriber.transcribe(tmp_path / "不存在的剧本.wav")

    message = str(exc_info.value)
    assert "不存在的剧本" in message  # 指名音频 stem
    assert str(tmp_path / "不存在的剧本.json") in message  # 指名期望的剧本路径
    assert "evals.sample" in message  # 给出补救动作


def test_transcribe_empty_script_returns_no_segments(tmp_path):
    write_script(tmp_path, "沉默", [])
    transcriber = ScriptedTranscriber(tmp_path)

    assert transcriber.transcribe(tmp_path / "沉默.wav") == []
