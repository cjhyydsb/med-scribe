from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.audio import AudioNamer, consultation_id_namer
from app.config import AppConfig
from app.db import Database
from app.extraction import Extractor
from app.routes import api_router
from app.service import ConsultationService
from app.transcription import Transcriber


def create_app(
    config: AppConfig,
    transcriber: Transcriber,
    extractor: Extractor,
    audio_namer: AudioNamer = consultation_id_namer,
) -> FastAPI:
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
    app.state.service = ConsultationService(config, app.state.db, transcriber, extractor, audio_namer)
    app.include_router(api_router)
    return app
