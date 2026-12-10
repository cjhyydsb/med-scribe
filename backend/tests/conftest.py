from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config import AppConfig
from app.fake_extractor import FakeExtractor
from app.fake_transcriber import FakeTranscriber
from app.app_factory import create_app
from evals.polling import poll_consultation_status


@pytest.fixture
def local_metadata(monkeypatch):
    import httpx
    from unittest.mock import Mock

    post = Mock(return_value=httpx.Response(200, request=httpx.Request('POST', 'http://localhost'), json={
        'details': {'format': 'gguf'}, 'model_info': {'general.architecture': 'synthetic'},
    }))
    monkeypatch.setattr(httpx, 'post', post)
    return post


@pytest.fixture
def make_client(tmp_path):
    """创建指向临时数据库/音频目录、可注入 Transcriber/Extractor 假件的测试客户端。"""

    def _make(transcriber=None, extractor=None):
        config = AppConfig(
            db_path=tmp_path / "med-scribe-test.db",
            audio_dir=tmp_path / "audio",
        )
        app = create_app(config, transcriber or FakeTranscriber(), extractor or FakeExtractor())
        return TestClient(app)

    return _make


def wait_for_status(client, consultation_id, statuses, timeout=5.0) -> dict:
    """轮询问诊详情直到进入给定状态集合，超时则失败（测试侧唯一一份）。

    轮询内核一份于 evals.polling（评测 harness 与测试共用，#37），
    此处只做失败口径：超时 pytest.fail。
    """
    detail, reached = poll_consultation_status(
        client, consultation_id, statuses=statuses, interval_s=0.02, timeout_s=timeout
    )
    if not reached:
        pytest.fail(f"等待问诊状态 {sorted(statuses)} 超时，最后状态为 {detail['status']}")
    return detail
