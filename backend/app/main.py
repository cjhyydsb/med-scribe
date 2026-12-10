from __future__ import annotations

import os
from pathlib import Path
from threading import Thread

from fastapi import FastAPI

from app.app_factory import create_app
from app.config import AppConfig
from app.extraction import Extractor
from app.fake_transcriber import FakeTranscriber
from app.product_extraction import build_product_extractor
from app.transcription import Transcriber


def _default_extractor() -> Extractor:
    impl = os.environ.get("EXTRACTION_IMPL", "fake").strip().lower()
    return build_product_extractor(
        impl, base_url=os.environ.get("OLLAMA_BASE_URL"), model=os.environ.get("OLLAMA_MODEL")
    )


def _default_transcriber() -> Transcriber:
    impl = os.environ.get("TRANSCRIPTION_IMPL", "fake").strip().lower()
    if impl == "fake":
        return FakeTranscriber()
    if impl == "funasr":
        from app.funasr_transcriber import FunASRTranscriber

        transcriber = FunASRTranscriber()
        Thread(target=transcriber.warmup, daemon=True).start()
        return transcriber
    raise RuntimeError(f"未知的 TRANSCRIPTION_IMPL={impl!r}，可选值：fake / funasr")


def _default_app() -> FastAPI:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    extractor = _default_extractor()
    return create_app(
        AppConfig(db_path=data_dir / "med-scribe.db", audio_dir=data_dir / "audio"),
        _default_transcriber(), extractor,
    )


app = _default_app()
