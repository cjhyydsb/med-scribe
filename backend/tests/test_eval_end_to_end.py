"""评测装配端到端：占位音频上传（过产品魔数校验）→ 转写分段与剧本一致。"""

from __future__ import annotations

import io
import json
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import AppConfig
from app.service import ConsultationService
from evals import eval_app
from evals.eval_app import create_eval_app, keep_original_namer


def wav_bytes(n_frames: int = 100) -> bytes:
    """最小但合法的单声道 wav（能过产品魔数校验：RIFF....WAVE）。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


SCRIPT_SEGMENTS = [
    {"speaker": "医生", "text": "您好，孩子哪里不舒服？"},
    {"speaker": "患者", "text": "咳嗽三天了，晚上厉害，还有点发烧。"},
    {"speaker": "医生", "text": "有痰吗？精神怎么样？"},
    {"speaker": "患者", "text": "白痰不多，精神还行。"},
]


def write_script(scripts_dir: Path, name: str) -> None:
    scripts_dir.mkdir(parents=True, exist_ok=True)
    payload = {"id": name, "source_id": "00000001", "disease": "小儿咳嗽", "segments": SCRIPT_SEGMENTS}
    (scripts_dir / f"{name}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def wait_for_status(client: TestClient, consultation_id: str, statuses: set[str], timeout=5.0) -> dict:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        body = client.get(f"/api/consultations/{consultation_id}").json()
        last = body["status"]
        if last in statuses:
            return body
        time.sleep(0.02)
    pytest.fail(f"等待问诊状态 {sorted(statuses)} 超时，最后状态为 {last}")


def test_upload_placeholder_audio_transcribes_script(tmp_path):
    """占位音频经产品 HTTP 上传→魔数校验→剧本转写器→分段与剧本一致。"""
    scripts_dir = tmp_path / "scripts"
    write_script(scripts_dir, "imcs21-dev-0001")
    config = AppConfig(db_path=tmp_path / "eval.db", audio_dir=tmp_path / "audio")

    app = create_eval_app(config, scripts_dir)
    with TestClient(app) as client:
        upload = client.post(
            "/api/consultations",
            files={"file": ("imcs21-dev-0001.wav", wav_bytes(), "audio/wav")},
        )
        assert upload.status_code == 201, upload.text
        cid = upload.json()["id"]

        body = wait_for_status(client, cid, {"draft_ready"})

    segments = body["segments"]
    assert [(seg["speaker"], seg["text"]) for seg in segments] == [
        (seg["speaker"], seg["text"]) for seg in SCRIPT_SEGMENTS
    ]
    # 时间为转写器合成的顺序毫秒
    assert segments[0]["start_ms"] == 0
    assert all(seg["start_ms"] <= seg["end_ms"] for seg in segments)


def test_upload_placeholder_audio_rejects_corrupted_audio(tmp_path):
    """评测装配不走旁门：魔数校验仍是产品实现，坏音频照样 400。"""
    scripts_dir = tmp_path / "scripts"
    write_script(scripts_dir, "imcs21-dev-0001")
    config = AppConfig(db_path=tmp_path / "eval.db", audio_dir=tmp_path / "audio")

    app = create_eval_app(config, scripts_dir)
    with TestClient(app) as client:
        resp = client.post(
            "/api/consultations",
            files={"file": ("imcs21-dev-0001.wav", b"not audio at all", "audio/wav")},
        )

    assert resp.status_code == 400
    assert "损坏" in resp.json()["detail"]


def test_upload_audio_keeps_original_filename_for_stem_lookup(tmp_path):
    """产品服务默认把音频改名为 <问诊id>.<ext>；评测装配保留原始文件名，
    剧本转写器才能按上传文件名 stem 查剧本。"""
    scripts_dir = tmp_path / "scripts"
    write_script(scripts_dir, "imcs21-dev-0001")
    config = AppConfig(db_path=tmp_path / "eval.db", audio_dir=tmp_path / "audio")

    app = create_eval_app(config, scripts_dir)
    with TestClient(app) as client:
        upload = client.post(
            "/api/consultations",
            files={"file": ("imcs21-dev-0001.wav", wav_bytes(), "audio/wav")},
        ).json()
        wait_for_status(client, upload["id"], {"draft_ready"})

    saved = [p.name for p in (tmp_path / "audio").iterdir()]
    assert saved == ["imcs21-dev-0001.wav"]


# ---------- 装配方式守卫：靠注入命名策略，不做运行时方法替换（#34） ----------


def test_eval_app_reuses_product_service_without_method_patches(tmp_path):
    """评测耦合面只有注入：service 是产品实例，无实例级方法替换（影子实现痕迹）。"""
    config = AppConfig(db_path=tmp_path / "eval.db", audio_dir=tmp_path / "audio")
    app = create_eval_app(config, tmp_path / "scripts")

    service = app.state.service
    assert isinstance(service, ConsultationService)
    # 影子实现靠把方法绑到实例上（service.create_from_upload = ...）；
    # 实例 __dict__ 里不得出现任何产品方法名。
    patched = {name for name in vars(service) if callable(getattr(type(service), name, None))}
    assert patched == set()


def test_eval_app_source_has_no_reach_into_product_privates():
    """评测装配不得触私有执行器/私有任务方法（锚定回归：防影子实现回潮）。"""
    source = Path(eval_app.__file__).read_text(encoding="utf-8")
    assert "_executor" not in source
    assert "_run_transcription" not in source


def test_keep_original_namer_returns_sanitized_original_name():
    """「保留原始文件名」adapter：返回原始 basename（防路径注入），与问诊 id 无关。"""
    assert keep_original_namer("abc123", "imcs21-dev-0001.wav", ".wav") == "imcs21-dev-0001.wav"
    # 防御：展示名若带路径成分，只留 basename（反斜杠归一是产品上传路径的
    # 前置职责，进入命名策略的展示名已不含分隔符）
    assert keep_original_namer("abc123", "../evil/x.wav", ".wav") == "x.wav"
