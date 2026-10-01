from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import AppConfig
from app.db import Database
from app.extraction import Extractor
from app.fake_extractor import FakeExtractor
from app.fake_transcriber import FakeTranscriber
from app.routes import api_router
from app.service import ConsultationService
from app.transcription import Transcriber


def create_app(config: AppConfig, transcriber: Transcriber, extractor: Extractor) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config.audio_dir.mkdir(parents=True, exist_ok=True)
        config.db_path.parent.mkdir(parents=True, exist_ok=True)
        app.state.db.init_schema()
        yield
        app.state.service.close()

    app = FastAPI(title="med-scribe", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": "请求参数有误，请上传 mp3、m4a 或 wav 格式的音频文件"})

    app.state.config = config
    app.state.db = Database(config.db_path)
    app.state.service = ConsultationService(config, app.state.db, transcriber, extractor)
    app.include_router(api_router)
    return app


def _default_app() -> FastAPI:
    """uvicorn 入口使用的默认应用：数据落在 backend/data/，转写与抽取均用假实现。"""
    data_dir = Path(__file__).resolve().parent.parent / "data"
    return create_app(
        AppConfig(db_path=data_dir / "med-scribe.db", audio_dir=data_dir / "audio"),
        FakeTranscriber(),
        FakeExtractor(),
    )


app = _default_app()
