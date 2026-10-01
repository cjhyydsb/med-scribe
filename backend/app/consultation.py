from __future__ import annotations

from enum import Enum


class ConsultationStatus(str, Enum):
    """问诊状态机：pending → transcribing → transcribed / failed。"""

    PENDING = "pending"
    TRANSCRIBING = "transcribing"
    TRANSCRIBED = "transcribed"
    FAILED = "failed"


ALLOWED_TRANSITIONS: dict[ConsultationStatus, set[ConsultationStatus]] = {
    ConsultationStatus.PENDING: {ConsultationStatus.TRANSCRIBING},
    ConsultationStatus.TRANSCRIBING: {ConsultationStatus.TRANSCRIBED, ConsultationStatus.FAILED},
    ConsultationStatus.TRANSCRIBED: set(),
    ConsultationStatus.FAILED: set(),
}
