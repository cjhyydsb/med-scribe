from __future__ import annotations

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import UploadFile

from app.audio import save_audio
from app.config import AppConfig
from app.db import Database
from app.transcription import Transcriber

logger = logging.getLogger(__name__)


class ConsultationService:
    """问诊应用服务：上传建档、异步调度转写任务、查询。"""

    def __init__(self, config: AppConfig, db: Database, transcriber: Transcriber) -> None:
        self._config = config
        self._db = db
        self._transcriber = transcriber
        self._executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="transcribe"
        )

    def close(self) -> None:
        self._executor.shutdown(wait=True)

    def create_from_upload(self, file: UploadFile) -> dict:
        """校验音频、落盘、创建 pending 问诊并异步提交转写任务。"""
        display_name = file.filename.replace("\\", "/").split("/")[-1]
        consultation_id = uuid.uuid4().hex
        audio_path = save_audio(self._config.audio_dir, consultation_id, display_name, file)
        record = self._db.insert_consultation(
            consultation_id=consultation_id,
            audio_file_name=display_name,
            audio_path=audio_path,
        )
        self._executor.submit(self._run_transcription, consultation_id, audio_path)
        return record

    def delete_consultation(self, consultation_id: str) -> bool:
        """删除问诊的全部数据库记录与磁盘音频文件，返回问诊是否存在。"""
        audio_path = self._db.delete_consultation(consultation_id)
        if audio_path is None:
            return False
        Path(audio_path).unlink(missing_ok=True)
        return True

    def _run_transcription(self, consultation_id: str, audio_path: Path) -> None:
        """后台任务：pending → transcribing →（transcribed | failed）。"""
        try:
            self._db.mark_transcribing(consultation_id)
            segments = self._transcriber.transcribe(audio_path)
            self._db.finish_transcription(consultation_id, segments)
        except Exception as exc:  # noqa: BLE001 —— 任何转写异常都落到 failed 态
            logger.exception("问诊 %s 转写失败", consultation_id)
            self._db.fail_transcription(consultation_id, f"转写失败：{exc}")
