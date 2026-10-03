from __future__ import annotations

import io
import sqlite3
import threading
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import AppConfig
from app.fake_extractor import FakeExtractor
from app.fake_transcriber import FakeTranscriber
from app.main import create_app
from app.transcription import TranscriptSegment


def wait_for_status(client, consultation_id, statuses, timeout=5.0) -> dict:
    """轮询问诊详情直到进入给定状态集合，超时则失败。"""
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        body = client.get(f"/api/consultations/{consultation_id}").json()
        last = body["status"]
        if last in statuses:
            return body
        time.sleep(0.02)
    pytest.fail(f"等待问诊状态 {sorted(statuses)} 超时，最后状态为 {last}")


class GatedTranscriber:
    """测试假件：进入 transcribe 后阻塞，直到测试放行。"""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def transcribe(self, audio_path):
        self.entered.set()
        self.release.wait(timeout=10)
        return [TranscriptSegment(speaker="医生", start_ms=0, end_ms=1500, text="测试转写")]


class ExplodingTranscriber:
    """测试假件：转写总是抛异常。"""

    def transcribe(self, audio_path):
        raise RuntimeError("模型加载失败")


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
        assert body["status"] in {"pending", "transcribing", "transcribed", "extracting", "draft_ready"}
        assert body["audio_file_name"] == "问诊录音.wav"

        # 上传后立即可轮询问诊状态
        detail = client.get(f"/api/consultations/{body['id']}")
        assert detail.status_code == 200
        assert detail.json()["id"] == body["id"]
        assert detail.json()["status"] in {"pending", "transcribing", "transcribed", "extracting", "draft_ready"}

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


def test_transcribing_state_visible_before_completion(make_client):
    transcriber = GatedTranscriber()
    with make_client(transcriber) as client:
        upload = client.post(
            "/api/consultations",
            files={"file": ("问诊.wav", wav_bytes(), "audio/wav")},
        ).json()
        cid = upload["id"]

        # 状态机进入 transcribing 并保持，直到假件放行
        body = wait_for_status(client, cid, {"transcribing"})
        assert transcriber.entered.wait(timeout=5)
        still = client.get(f"/api/consultations/{cid}").json()
        assert still["status"] == "transcribing"
        assert still["segments"] == []

        transcriber.release.set()
        done = wait_for_status(client, cid, {"draft_ready"})
        assert done["status"] == "draft_ready"
        assert done["segments"] != []


def test_upload_transcribes_to_segments(make_client):
    with make_client() as client:
        upload = client.post(
            "/api/consultations",
            files={"file": ("问诊.wav", wav_bytes(), "audio/wav")},
        ).json()
        cid = upload["id"]

        body = wait_for_status(client, cid, {"draft_ready"})

    segments = body["segments"]
    assert len(segments) == 5
    assert {seg["speaker"] for seg in segments} == {"医生", "患者", "其他"}
    for seg in segments:
        assert isinstance(seg["id"], int)  # 分段 ID 供初稿锚点引用
        assert seg["start_ms"] <= seg["end_ms"]
        assert seg["text"]
    assert segments[0]["speaker"] == "医生"
    assert segments[0]["text"] == "您好，请坐。今天哪里不舒服？"
    assert segments[0]["start_ms"] == 0
    assert segments[-1]["speaker"] == "其他"


def test_transcriber_failure_sets_failed_with_chinese_message(make_client):
    with make_client(ExplodingTranscriber()) as client:
        upload = client.post(
            "/api/consultations",
            files={"file": ("问诊.wav", wav_bytes(), "audio/wav")},
        ).json()
        cid = upload["id"]

        body = wait_for_status(client, cid, {"failed"})

    assert body["status"] == "failed"
    assert "转写失败" in body["error_message"]
    assert body["segments"] == []


def test_delete_removes_record_and_audio_file(make_client, tmp_path):
    with make_client() as client:
        upload = client.post(
            "/api/consultations",
            files={"file": ("问诊.wav", wav_bytes(), "audio/wav")},
        ).json()
        cid = upload["id"]
        wait_for_status(client, cid, {"draft_ready"})

        resp = client.delete(f"/api/consultations/{cid}")

        assert resp.status_code == 204
        # 删除后再访问 404、列表不再出现
        assert client.get(f"/api/consultations/{cid}").status_code == 404
        assert client.get("/api/consultations").json() == []

    # SQLite 记录（问诊行、转写分段、初稿字段）与磁盘音频文件均被清除
    conn = sqlite3.connect(tmp_path / "med-scribe-test.db")
    try:
        assert conn.execute("SELECT COUNT(*) FROM consultations").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM transcript_segments").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM draft_fields").fetchone()[0] == 0
    finally:
        conn.close()
    assert list((tmp_path / "audio").iterdir()) == []


def test_delete_unknown_consultation_returns_404(make_client):
    with make_client() as client:
        resp = client.delete("/api/consultations/not-exist")

    assert resp.status_code == 404
    assert resp.json()["detail"] == "问诊不存在"


def test_delete_keeps_other_consultations(make_client, tmp_path):
    with make_client() as client:
        keep = client.post(
            "/api/consultations",
            files={"file": ("保留.wav", wav_bytes(), "audio/wav")},
        ).json()
        drop = client.post(
            "/api/consultations",
            files={"file": ("删除.wav", wav_bytes(), "audio/wav")},
        ).json()
        wait_for_status(client, keep["id"], {"draft_ready"})
        wait_for_status(client, drop["id"], {"draft_ready"})

        assert client.delete(f"/api/consultations/{drop['id']}").status_code == 204

        # 未被删除的问诊：详情可见、仍在列表中、音频文件完好
        assert client.get(f"/api/consultations/{keep['id']}").status_code == 200
        lst = client.get("/api/consultations").json()
        assert [item["id"] for item in lst] == [keep["id"]]
        assert client.get(f"/api/consultations/{drop['id']}").status_code == 404

    remaining = [p.name for p in (tmp_path / "audio").iterdir()]
    assert len(remaining) == 1
    assert remaining[0].startswith(keep["id"])


def test_delete_while_transcribing_stays_deleted(make_client, tmp_path):
    """转写进行中删除问诊：后台任务结束后不复活任何记录或文件。"""
    transcriber = GatedTranscriber()
    with make_client(transcriber) as client:
        upload = client.post(
            "/api/consultations",
            files={"file": ("问诊.wav", wav_bytes(), "audio/wav")},
        ).json()
        cid = upload["id"]
        wait_for_status(client, cid, {"transcribing"})
        assert transcriber.entered.wait(timeout=5)

        assert client.delete(f"/api/consultations/{cid}").status_code == 204

        transcriber.release.set()
    # with 块退出触发 lifespan 关闭线程池，此时后台任务已结束

    conn = sqlite3.connect(tmp_path / "med-scribe-test.db")
    try:
        assert conn.execute("SELECT COUNT(*) FROM consultations").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM transcript_segments").fetchone()[0] == 0
    finally:
        conn.close()
    assert list((tmp_path / "audio").iterdir()) == []


def test_list_shows_history_newest_first(make_client):
    with make_client() as client:
        first = client.post(
            "/api/consultations",
            files={"file": ("第一次问诊.wav", wav_bytes(), "audio/wav")},
        ).json()
        time.sleep(0.01)
        second = client.post(
            "/api/consultations",
            files={"file": ("第二次问诊.wav", wav_bytes(), "audio/wav")},
        ).json()

        wait_for_status(client, first["id"], {"draft_ready"})
        wait_for_status(client, second["id"], {"draft_ready"})

        lst = client.get("/api/consultations").json()

    assert len(lst) == 2
    assert [item["id"] for item in lst] == [second["id"], first["id"]]
    assert {item["audio_file_name"] for item in lst} == {"第一次问诊.wav", "第二次问诊.wav"}
    assert all(item["status"] == "draft_ready" for item in lst)


# ---------- 音频命名策略：可注入缝，默认 <问诊id>.<ext>（#34） ----------


def test_upload_default_naming_is_consultation_id_ext(make_client, tmp_path):
    """默认命名守卫：不注入策略时落盘文件名恰为 <问诊id>.<ext>。"""
    with make_client() as client:
        upload = client.post(
            "/api/consultations",
            files={"file": ("问诊录音.wav", wav_bytes(), "audio/wav")},
        ).json()
        wait_for_status(client, upload["id"], {"draft_ready"})

    assert [p.name for p in (tmp_path / "audio").iterdir()] == [f"{upload['id']}.wav"]


def test_upload_accepts_injected_audio_namer(tmp_path):
    """可注入缝：create_app 接受命名策略，落盘名随之；展示名/状态机照旧。"""

    def dated_namer(consultation_id: str, display_name: str, ext: str) -> str:
        return f"2026-10-03-{consultation_id}{ext}"

    config = AppConfig(
        db_path=tmp_path / "med-scribe-test.db", audio_dir=tmp_path / "audio"
    )
    app = create_app(config, FakeTranscriber(), FakeExtractor(), audio_namer=dated_namer)
    with TestClient(app) as client:
        upload = client.post(
            "/api/consultations",
            files={"file": ("问诊录音.wav", wav_bytes(), "audio/wav")},
        ).json()
        body = wait_for_status(client, upload["id"], {"draft_ready"})

    assert body["audio_file_name"] == "问诊录音.wav"  # 展示名不因策略改变
    saved = [p.name for p in (tmp_path / "audio").iterdir()]
    assert saved == [f"2026-10-03-{upload['id']}.wav"]


def test_injected_audio_namer_still_validates_magic(tmp_path):
    """命名策略不旁路校验：注入策略后坏音频照样 400，零落盘。"""
    config = AppConfig(
        db_path=tmp_path / "med-scribe-test.db", audio_dir=tmp_path / "audio"
    )
    app = create_app(config, FakeTranscriber(), FakeExtractor(), audio_namer=lambda *a: "x.wav")
    with TestClient(app) as client:
        resp = client.post(
            "/api/consultations",
            files={"file": ("问诊.wav", b"not audio at all", "audio/wav")},
        )

    assert resp.status_code == 400
    assert "损坏" in resp.json()["detail"]
    assert not (tmp_path / "audio").exists() or list((tmp_path / "audio").iterdir()) == []
