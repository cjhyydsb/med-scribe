from __future__ import annotations

import io
import wave
from pathlib import Path

import pytest


def wav_bytes(n_frames: int = 100) -> bytes:
    """构造一个最小但合法的单声道 wav 文件内容。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


def test_list_initially_empty(make_client):
    with make_client() as client:
        resp = client.get("/api/consultations")

    assert resp.status_code == 200
    assert resp.json() == []


def test_upload_wav_creates_consultation(make_client, tmp_path):
    with make_client() as client:
        resp = client.post(
            "/api/consultations",
            files={"file": ("问诊录音.wav", wav_bytes(), "audio/wav")},
        )

        assert resp.status_code == 201
        body = resp.json()
        assert body["id"]
        assert body["status"] in {"pending", "transcribing", "transcribed"}
        assert body["audio_file_name"] == "问诊录音.wav"

        # 上传后立即可轮询问诊状态
        detail = client.get(f"/api/consultations/{body['id']}")
        assert detail.status_code == 200
        assert detail.json()["id"] == body["id"]
        assert detail.json()["status"] in {"pending", "transcribing", "transcribed"}

    # 音频文件已落盘到音频目录
    saved = list((tmp_path / "audio").iterdir())
    assert len(saved) == 1
    assert saved[0].suffix == ".wav"


def test_upload_rejects_unsupported_format(make_client):
    with make_client() as client:
        resp = client.post(
            "/api/consultations",
            files={"file": ("录音.txt", "文字内容".encode("utf-8"), "text/plain")},
        )

    assert resp.status_code == 400
    assert "不支持的音频格式" in resp.json()["detail"]
    assert "mp3" in resp.json()["detail"]


@pytest.mark.parametrize(
    "filename,payload",
    [
        ("坏文件.wav", b"this is not audio at all"),
        ("坏文件.mp3", b"\x00\x01\x02garbage"),
        ("坏文件.m4a", b"garbage"),
    ],
)
def test_upload_rejects_corrupted_audio(make_client, filename, payload):
    with make_client() as client:
        resp = client.post(
            "/api/consultations",
            files={"file": (filename, payload, "application/octet-stream")},
        )

    assert resp.status_code == 400
    assert "损坏" in resp.json()["detail"]


@pytest.mark.parametrize(
    "filename,payload",
    [
        ("录音.mp3", b"ID3\x04\x00\x00\x00\x00\x00\x00"),
        ("录音.m4a", b"\x00\x00\x00\x20ftypM4A \x00\x00\x00\x00"),
    ],
)
def test_upload_accepts_mp3_and_m4a(make_client, tmp_path, filename, payload):
    with make_client() as client:
        resp = client.post(
            "/api/consultations",
            files={"file": (filename, payload, "application/octet-stream")},
        )

    assert resp.status_code == 201
    assert resp.json()["audio_file_name"] == filename
    assert list((tmp_path / "audio").iterdir())[0].suffix == Path(filename).suffix


def test_unknown_consultation_returns_404(make_client):
    with make_client() as client:
        resp = client.get("/api/consultations/not-exist")

    assert resp.status_code == 404
    assert resp.json()["detail"] == "问诊不存在"


def test_upload_without_file_returns_chinese_error(make_client):
    with make_client() as client:
        resp = client.post("/api/consultations")

    assert resp.status_code == 422
    assert "音频文件" in resp.json()["detail"]
