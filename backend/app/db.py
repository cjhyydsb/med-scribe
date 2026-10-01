from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from app.consultation import ConsultationStatus

_SCHEMA = """
CREATE TABLE IF NOT EXISTS consultations (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    audio_file_name TEXT NOT NULL,
    audio_path TEXT NOT NULL,
    error_message TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS transcript_segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    consultation_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    speaker TEXT NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    text TEXT NOT NULL
);
"""


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


class Database:
    """SQLite 访问层。每次操作独立短连接，线程安全，适合后台任务并发写入。"""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def init_schema(self) -> None:
        with _connect(self._db_path) as conn:
            conn.executescript(_SCHEMA)

    def insert_consultation(
        self, *, consultation_id: str, audio_file_name: str, audio_path: Path
    ) -> dict:
        created_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        with _connect(self._db_path) as conn:
            conn.execute(
                "INSERT INTO consultations (id, status, audio_file_name, audio_path, error_message, created_at) "
                "VALUES (?, ?, ?, ?, NULL, ?)",
                (
                    consultation_id,
                    ConsultationStatus.PENDING.value,
                    audio_file_name,
                    str(audio_path),
                    created_at,
                ),
            )
        return self.get_consultation(consultation_id)  # type: ignore[return-value]

    def get_consultation(self, consultation_id: str) -> dict | None:
        with _connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT id, status, audio_file_name, error_message, created_at "
                "FROM consultations WHERE id = ?",
                (consultation_id,),
            ).fetchone()
            if row is None:
                return None
            segments = conn.execute(
                "SELECT speaker, start_ms, end_ms, text FROM transcript_segments "
                "WHERE consultation_id = ? ORDER BY idx",
                (consultation_id,),
            ).fetchall()
        record = dict(row)
        record["segments"] = [dict(seg) for seg in segments]
        return record

    def list_consultations(self) -> list[dict]:
        with _connect(self._db_path) as conn:
            rows = conn.execute(
                "SELECT id, status, audio_file_name, created_at FROM consultations "
                "ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
        return [dict(row) for row in rows]
