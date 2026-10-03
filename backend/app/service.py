from __future__ import annotations

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import UploadFile

from app.audio import AudioNamer, consultation_id_namer, save_audio
from app.config import AppConfig
from app.consultation import ConsultationStatus
from app.contracts import validate_draft_payload
from app.db import Database, FINAL_VISIBLE_STATUSES, InvalidStatusError
from app.extraction import (
    Draft,
    Extractor,
    TranscriptSegmentWithId,
    missing_anchor_ids,
)
from app.pdf_export import export_filename, render_medical_record_pdf
from app.transcription import Transcriber

logger = logging.getLogger(__name__)


def _normalize_optional(value: str | None) -> str | None:
    """患者信息字段：去空白，空串视为未填写（存 NULL）。"""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


class ConsultationService:
    """问诊应用服务：上传建档、异步调度转写与抽取任务、查询。"""

    def __init__(
        self,
        config: AppConfig,
        db: Database,
        transcriber: Transcriber,
        extractor: Extractor,
        audio_namer: AudioNamer = consultation_id_namer,
    ) -> None:
        self._config = config
        self._db = db
        self._transcriber = transcriber
        self._extractor = extractor
        self._audio_namer = audio_namer
        self._executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="transcribe"
        )

    def close(self) -> None:
        self._executor.shutdown(wait=True)

    def create_from_upload(self, file: UploadFile) -> dict:
        """校验音频、落盘、创建 pending 问诊并异步提交转写任务。

        落盘文件名由命名策略给出（默认 <问诊id>.<ext>；构造时可注入）。
        """
        display_name = file.filename.replace("\\", "/").split("/")[-1]
        consultation_id = uuid.uuid4().hex
        audio_path = save_audio(
            self._config.audio_dir, consultation_id, display_name, file, namer=self._audio_namer
        )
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

    def edit_draft_field(self, consultation_id: str, field_key: str, text: str) -> dict | None:
        """编辑当前工作副本的单个病历字段；空文本清空该字段。初稿快照不变。"""
        return self._db.update_working_field(consultation_id, field_key, text)

    def update_patient_info(
        self, consultation_id: str, *, name: str | None, gender: str | None, age: str | None
    ) -> dict:
        """手填患者信息（问诊级元数据，不参与抽取）。空字符串归一为未填写（None）。"""
        normalized = {
            "name": _normalize_optional(name),
            "gender": _normalize_optional(gender),
            "age": _normalize_optional(age),
        }
        return self._db.update_patient(consultation_id, **normalized)

    def finalize_consultation(self, consultation_id: str) -> dict:
        """保存定稿：把当前工作副本冻结为定稿，返回问诊详情（含初稿快照与定稿）。"""
        self._db.finalize_consultation(consultation_id)
        record = self._db.get_consultation(consultation_id)
        if record is None:  # 统一迁移入口已保证存在，防御性兜底
            raise KeyError(consultation_id)
        return record

    def get_diff(self, consultation_id: str) -> list[dict]:
        """初稿与定稿的字段级差异（仅 finalized 态可查）。"""
        return self._db.get_diff(consultation_id)

    def export_pdf(self, consultation_id: str) -> tuple[str, bytes]:
        """导出定稿病历 PDF（仅 finalized 态允许），返回 (文件名, PDF 字节)。

        前置校验与详情载荷组装共用可见性一处裁决（FINAL_VISIBLE_STATUSES）。
        """
        record = self._db.get_consultation(consultation_id)
        if record is None:
            raise KeyError(consultation_id)
        if record["status"] not in FINAL_VISIBLE_STATUSES:
            raise InvalidStatusError(
                f"问诊当前状态为 {record['status']}，导出 PDF 仅在 "
                f"{ConsultationStatus.FINALIZED.value} 状态下允许"
            )
        return export_filename(record), render_medical_record_pdf(record)

    def _run_transcription(self, consultation_id: str, audio_path: Path) -> None:
        """后台任务：pending → transcribing →（transcribed | failed），转写成功后接续抽取。"""
        try:
            self._db.mark_transcribing(consultation_id)
            segments = self._transcriber.transcribe(audio_path)
            self._db.finish_transcription(consultation_id, segments)
        except Exception as exc:  # noqa: BLE001 —— 任何转写异常都落到 failed 态
            logger.exception("问诊 %s 转写失败", consultation_id)
            self._db.fail_transcription(consultation_id, f"转写失败：{exc}")
            return
        self._run_extraction(consultation_id)

    def _run_extraction(self, consultation_id: str) -> None:
        """后台任务：transcribed → extracting →（draft_ready | failed）。"""
        try:
            self._db.mark_extracting(consultation_id)
            segments = self._db.list_segments(consultation_id)
            draft = self._extractor.extract(segments)
            self._check_draft(draft, segments)
            self._db.save_draft(consultation_id, draft)
        except Exception as exc:  # noqa: BLE001 —— 任何抽取异常都落到 failed 态
            logger.exception("问诊 %s 初稿生成失败", consultation_id)
            self._db.fail_extraction(consultation_id, f"初稿生成失败：{exc}")

    @staticmethod
    def _check_draft(draft: Draft, segments: list[TranscriptSegmentWithId]) -> None:
        """红线校验：输出符合契约，且锚点指向真实存在的转写分段（ADR-0004）。

        锚点有效性循环与跑批派生视图同一来源（app.extraction.missing_anchor_ids，
        票 #38）；此处只保留产品侧口径：任一违例字段即抛错，抽取落 failed。
        """
        validate_draft_payload(draft.to_payload())
        missing_by_field = missing_anchor_ids(
            {
                key: value.anchor_segment_ids if value is not None else None
                for key, value in draft.fields.items()
            },
            {seg.id for seg in segments},
        )
        # 违例即抛且只抛首条（产品侧口径：任一违例字段即 failed，消息取首项）；
        # 无违例时不抛，正常落 draft。
        if missing_by_field:
            key, missing = next(iter(missing_by_field.items()))
            raise ValueError(f"字段 {key} 的锚点指向不存在的转写分段：{sorted(missing)}")
