from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config import AppConfig
from app.fake_extractor import FakeExtractor
from app.fake_transcriber import FakeTranscriber
from app.main import create_app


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
