from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from app.config import AppConfig
from app.db import Database
from app.fake_transcriber import FakeTranscriber
from app.routes import api_router
from app.transcription import Transcriber


def create_app(config: AppConfig, transcriber: Transcriber) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config.audio_dir.mkdir(parents=True, exist_ok=True)
        config.db_path.parent.mkdir(parents=True, exist_ok=True)
        app.state.db.init_schema()
        yield

    app = FastAPI(title="med-scribe", lifespan=lifespan)
    app.state.config = config
    app.state.db = Database(config.db_path)
    app.state.transcriber = transcriber
    app.include_router(api_router)
    return app


def _default_app() -> FastAPI:
    """uvicorn 入口使用的默认应用：数据落在 backend/data/，转写用假实现。"""
    data_dir = Path(__file__).resolve().parent.parent / "data"
    return create_app(
        AppConfig(db_path=data_dir / "med-scribe.db", audio_dir=data_dir / "audio"),
        FakeTranscriber(),
    )


app = _default_app()
