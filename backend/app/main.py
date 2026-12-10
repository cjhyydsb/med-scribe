from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.audio import AudioNamer, consultation_id_namer
from app.config import AppConfig
from app.db import Database
from app.extraction import Extractor
from app.extractor_factory import build_extractor
from app.fake_transcriber import FakeTranscriber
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


def _default_extractor() -> Extractor:
    """按环境变量选择抽取实现（docs/integration.md）：

    - EXTRACTION_IMPL：fake（默认，行为与现状一致）| ollama（真实 LLM 抽取）
    - OLLAMA_BASE_URL：ollama 档服务地址（缺省 app.extractor_factory.DEFAULT_BASE_URL）
    - OLLAMA_MODEL：ollama 档模型名（缺省 app.extractor_factory.DEFAULT_MODEL，ADR-0006 开发档）

    fake/ollama 分派与默认值统一走 app.extractor_factory（唯一源，评测 harness 共用）。
    """
    impl = os.environ.get("EXTRACTION_IMPL", "fake").strip().lower()
    try:
        return build_extractor(
            impl,
            base_url=os.environ.get("OLLAMA_BASE_URL"),
            model=os.environ.get("OLLAMA_MODEL"),
            api_key=os.environ.get("ZAI_API_KEY"),
        )
    except ValueError:
        raise RuntimeError(
            f"未知的 EXTRACTION_IMPL={impl!r}，可选值：fake / ollama / zai"
        ) from None


def _default_transcriber() -> Transcriber:
    """按环境变量选择转写实现：fake（默认，假件）| funasr（SenseVoice 真实现）。"""
    impl = os.environ.get("TRANSCRIPTION_IMPL", "fake").strip().lower()
    if impl == "fake":
        return FakeTranscriber()
    if impl == "funasr":
        import threading

        from app.funasr_transcriber import FunASRTranscriber

        transcriber = FunASRTranscriber()
        # 后台预热：模型加载分钟级，提前到启动期完成，首次上传即推理
        threading.Thread(target=transcriber.warmup, daemon=True).start()
        return transcriber
    raise RuntimeError(f"未知的 TRANSCRIPTION_IMPL={impl!r}，可选值：fake / funasr") from None


def _default_app() -> FastAPI:
    """uvicorn 入口使用的默认应用：数据落在 backend/data/，转写用假实现，
    抽取实现经 EXTRACTION_IMPL 环境变量选择（默认假件）。"""
    data_dir = Path(__file__).resolve().parent.parent / "data"
    return create_app(
        AppConfig(db_path=data_dir / "med-scribe.db", audio_dir=data_dir / "audio"),
        _default_transcriber(),
        _default_extractor(),
    )


app = _default_app()
