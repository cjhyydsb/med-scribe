from __future__ import annotations

import uuid

from fastapi import UploadFile

from app.audio import save_audio
from app.config import AppConfig
from app.db import Database


class ConsultationService:
    """问诊应用服务：上传建档、转写调度、查询。"""

    def __init__(self, config: AppConfig, db: Database) -> None:
        self._config = config
        self._db = db

    def create_from_upload(self, file: UploadFile) -> dict:
        """校验音频、落盘并创建 pending 状态的问诊。"""
        display_name = file.filename.replace("\\", "/").split("/")[-1]
        consultation_id = uuid.uuid4().hex
        audio_path = save_audio(self._config.audio_dir, consultation_id, display_name, file)
        return self._db.insert_consultation(
            consultation_id=consultation_id,
            audio_file_name=display_name,
            audio_path=audio_path,
        )
