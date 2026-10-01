from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from app.consultation import ConsultationStatus
from app.extraction import DRAFT_FIELD_KEYS, Draft, TranscriptSegmentWithId
from app.transcription import TranscriptSegment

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
CREATE TABLE IF NOT EXISTS draft_fields (
    consultation_id TEXT NOT NULL,
    field_key TEXT NOT NULL,
    text TEXT NOT NULL,
    anchor_segment_ids TEXT NOT NULL,
    PRIMARY KEY (consultation_id, field_key)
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
                "SELECT id, speaker, start_ms, end_ms, text FROM transcript_segments "
                "WHERE consultation_id = ? ORDER BY idx",
                (consultation_id,),
            ).fetchall()
            draft_rows = conn.execute(
                "SELECT field_key, text, anchor_segment_ids FROM draft_fields "
                "WHERE consultation_id = ?",
                (consultation_id,),
            ).fetchall()
        record = dict(row)
        record["segments"] = [dict(seg) for seg in segments]
        record["draft"] = self._draft_payload(draft_rows, row["status"])
        return record

    @staticmethod
    def _draft_payload(rows: list, status: str) -> dict | None:
        """初稿仅在 draft_ready 态可见；无行的字段即对话未提及（null）。"""
        if status != ConsultationStatus.DRAFT_READY.value:
            return None
        draft = {key: None for key in DRAFT_FIELD_KEYS}
        for row in rows:
            draft[row["field_key"]] = {
                "text": row["text"],
                "anchor_segment_ids": json.loads(row["anchor_segment_ids"]),
            }
        return draft

    def list_consultations(self) -> list[dict]:
        with _connect(self._db_path) as conn:
            rows = conn.execute(
                "SELECT id, status, audio_file_name, created_at FROM consultations "
                "ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def mark_transcribing(self, consultation_id: str) -> None:
        """状态机流转：pending → transcribing（条件更新保证不重复流转）。"""
        with _connect(self._db_path) as conn:
            cur = conn.execute(
                "UPDATE consultations SET status = ? WHERE id = ? AND status = ?",
                (ConsultationStatus.TRANSCRIBING.value, consultation_id, ConsultationStatus.PENDING.value),
            )
            if cur.rowcount != 1:
                raise RuntimeError(f"问诊 {consultation_id} 不处于 pending 状态，无法开始转写")

    def finish_transcription(
        self, consultation_id: str, segments: list[TranscriptSegment]
    ) -> None:
        """状态机流转：transcribing → transcribed，并落库转写分段（同一事务）。"""
        rows = [
            (
                consultation_id,
                idx,
                seg.speaker,
                seg.start_ms,
                seg.end_ms,
                seg.text,
            )
            for idx, seg in enumerate(segments)
        ]
        with _connect(self._db_path) as conn:
            cur = conn.execute(
                "UPDATE consultations SET status = ? WHERE id = ? AND status = ?",
                (ConsultationStatus.TRANSCRIBED.value, consultation_id, ConsultationStatus.TRANSCRIBING.value),
            )
            if cur.rowcount != 1:
                raise RuntimeError(f"问诊 {consultation_id} 不处于 transcribing 状态，无法完成转写")
            conn.execute(
                "DELETE FROM transcript_segments WHERE consultation_id = ?", (consultation_id,)
            )
            conn.executemany(
                "INSERT INTO transcript_segments "
                "(consultation_id, idx, speaker, start_ms, end_ms, text) VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )

    def fail_transcription(self, consultation_id: str, message: str) -> None:
        """状态机流转：transcribing → failed，记录中文错误信息。"""
        with _connect(self._db_path) as conn:
            conn.execute(
                "UPDATE consultations SET status = ?, error_message = ? "
                "WHERE id = ? AND status = ?",
                (
                    ConsultationStatus.FAILED.value,
                    message,
                    consultation_id,
                    ConsultationStatus.TRANSCRIBING.value,
                ),
            )

    def list_segments(self, consultation_id: str) -> list[TranscriptSegmentWithId]:
        """读取问诊的转写分段（带数据库分段 ID），按对话顺序返回。"""
        with _connect(self._db_path) as conn:
            rows = conn.execute(
                "SELECT id, speaker, start_ms, end_ms, text FROM transcript_segments "
                "WHERE consultation_id = ? ORDER BY idx",
                (consultation_id,),
            ).fetchall()
        return [
            TranscriptSegmentWithId(
                id=row["id"],
                speaker=row["speaker"],
                start_ms=row["start_ms"],
                end_ms=row["end_ms"],
                text=row["text"],
            )
            for row in rows
        ]

    def mark_extracting(self, consultation_id: str) -> None:
        """状态机流转：transcribed → extracting（条件更新保证不重复流转）。"""
        with _connect(self._db_path) as conn:
            cur = conn.execute(
                "UPDATE consultations SET status = ? WHERE id = ? AND status = ?",
                (ConsultationStatus.EXTRACTING.value, consultation_id, ConsultationStatus.TRANSCRIBED.value),
            )
            if cur.rowcount != 1:
                raise RuntimeError(f"问诊 {consultation_id} 不处于 transcribed 状态，无法开始抽取")

    def save_draft(self, consultation_id: str, draft: Draft) -> None:
        """状态机流转：extracting → draft_ready，并落库初稿字段（同一事务）。

        每个非空字段一行（字段级存储，支撑后续 T4 字段级保存定稿）；
        对话未提及的字段不落行，读取时补 null。
        """
        rows = [
            (
                consultation_id,
                key,
                value.text,
                json.dumps(list(value.anchor_segment_ids)),
            )
            for key, value in draft.fields.items()
            if value is not None
        ]
        with _connect(self._db_path) as conn:
            cur = conn.execute(
                "UPDATE consultations SET status = ? WHERE id = ? AND status = ?",
                (ConsultationStatus.DRAFT_READY.value, consultation_id, ConsultationStatus.EXTRACTING.value),
            )
            if cur.rowcount != 1:
                raise RuntimeError(f"问诊 {consultation_id} 不处于 extracting 状态，无法完成初稿")
            conn.execute(
                "DELETE FROM draft_fields WHERE consultation_id = ?", (consultation_id,)
            )
            conn.executemany(
                "INSERT INTO draft_fields (consultation_id, field_key, text, anchor_segment_ids) "
                "VALUES (?, ?, ?, ?)",
                rows,
            )

    def fail_extraction(self, consultation_id: str, message: str) -> None:
        """状态机流转：extracting → failed，记录中文错误信息。"""
        with _connect(self._db_path) as conn:
            conn.execute(
                "UPDATE consultations SET status = ?, error_message = ? "
                "WHERE id = ? AND status = ?",
                (
                    ConsultationStatus.FAILED.value,
                    message,
                    consultation_id,
                    ConsultationStatus.EXTRACTING.value,
                ),
            )

    def delete_consultation(self, consultation_id: str) -> str | None:
        """删除问诊及其全部关联数据，返回被删问诊的音频路径（问诊不存在则 None）。

        自动清理所有以 consultation_id 关联该问诊的表（转写分段、
        病历初稿字段，以及后续票据加入的定稿等），同一事务内删除。
        """
        with _connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT audio_path FROM consultations WHERE id = ?", (consultation_id,)
            ).fetchone()
            if row is None:
                return None
            for table in _consultation_linked_tables(conn):
                conn.execute(
                    f"DELETE FROM {table} WHERE consultation_id = ?", (consultation_id,)
                )
            conn.execute("DELETE FROM consultations WHERE id = ?", (consultation_id,))
        return row["audio_path"]


def _consultation_linked_tables(conn: sqlite3.Connection) -> list[str]:
    """列出所有含 consultation_id 列的表（不含 consultations 自身）。

    表名来自 sqlite_master 而非用户输入，拼接 SQL 是安全的。
    """
    names = [
        r["name"]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    ]
    linked = []
    for name in names:
        if name == "consultations":
            continue
        columns = conn.execute(f'PRAGMA table_info("{name}")').fetchall()
        if any(col["name"] == "consultation_id" for col in columns):
            linked.append(name)
    return linked
