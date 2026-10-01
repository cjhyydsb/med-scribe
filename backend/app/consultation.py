from __future__ import annotations

from enum import Enum


class ConsultationStatus(str, Enum):
    """问诊状态机：pending → transcribing → transcribed → extracting → draft_ready → finalized；
    转写或抽取任一环节失败都落 failed（error_message 区分"转写失败"/"初稿生成失败"）。
    """

    PENDING = "pending"
    TRANSCRIBING = "transcribing"
    TRANSCRIBED = "transcribed"
    EXTRACTING = "extracting"
    DRAFT_READY = "draft_ready"
    FINALIZED = "finalized"
    FAILED = "failed"
