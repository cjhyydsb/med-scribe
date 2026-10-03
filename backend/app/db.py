from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

from app.consultation import ConsultationStatus
from app.extraction import DRAFT_FIELD_KEYS, Draft, TranscriptSegmentWithId
from app.transcription import TranscriptSegment


class InvalidStatusError(RuntimeError):
    """问诊当前状态不允许该操作（HTTP 层映射为 409）。"""


class _Transition(NamedTuple):
    """一条合法迁移：报错口径的中文动作名 + 是否需人工触发（定稿）。"""

    action: str
    manual: bool = False


#: 问诊状态机合法迁移表（迁移合法性的唯一数据定义，db 持有）。
#: 全部状态 UPDATE（含定稿）统一经 _transition 查此表执行，表外组合一律非法。
_LEGAL_TRANSITIONS: dict[tuple[ConsultationStatus, ConsultationStatus], _Transition] = {
    (ConsultationStatus.PENDING, ConsultationStatus.TRANSCRIBING): _Transition("开始转写"),
    (ConsultationStatus.TRANSCRIBING, ConsultationStatus.TRANSCRIBED): _Transition("完成转写"),
    (ConsultationStatus.TRANSCRIBING, ConsultationStatus.FAILED): _Transition("标记转写失败"),
    (ConsultationStatus.TRANSCRIBED, ConsultationStatus.EXTRACTING): _Transition("开始抽取"),
    (ConsultationStatus.EXTRACTING, ConsultationStatus.DRAFT_READY): _Transition("完成初稿"),
    (ConsultationStatus.EXTRACTING, ConsultationStatus.FAILED): _Transition("标记初稿生成失败"),
    (ConsultationStatus.DRAFT_READY, ConsultationStatus.FINALIZED): _Transition("保存定稿", manual=True),
}


def is_legal_transition(from_status: ConsultationStatus, to_status: ConsultationStatus) -> bool:
    """迁移合法性一处裁决（对外只读 interface）：(from, to) 是否为合法迁移。

    非法迁移的断言（测试与文档）经此查询，不触私有表。
    """
    return (from_status, to_status) in _LEGAL_TRANSITIONS


def legal_transitions() -> tuple[tuple[ConsultationStatus, ConsultationStatus], ...]:
    """合法迁移表的只读视图（迁移对全集，供测试断言表形状）。"""
    return tuple(_LEGAL_TRANSITIONS)


#: 终态判定一处裁决（自迁移表推导，值集合，与详情 JSON 的 status 直接比对）：
#: 自动迁移的终点且非自动迁移起点的状态——draft_ready（出边仅剩人工定稿）与
#: failed（吸收态），即上传后后台管线必然停驻的状态。评测轮询与测试等待
#: 「等到停」共用此口径，不再各自声明。
_AUTOMATIC_EDGES = {
    (src, dst) for (src, dst), spec in _LEGAL_TRANSITIONS.items() if not spec.manual
}
PIPELINE_TERMINAL_STATUSES = frozenset(
    dst.value
    for _src, dst in _AUTOMATIC_EDGES
    if dst not in {src for src, _d in _AUTOMATIC_EDGES}
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS consultations (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    audio_file_name TEXT NOT NULL,
    audio_path TEXT NOT NULL,
    error_message TEXT,
    patient_name TEXT,
    patient_gender TEXT,
    patient_age TEXT,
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
CREATE TABLE IF NOT EXISTS draft_working_fields (
    consultation_id TEXT NOT NULL,
    field_key TEXT NOT NULL,
    text TEXT NOT NULL,
    anchor_segment_ids TEXT NOT NULL,
    PRIMARY KEY (consultation_id, field_key)
);
CREATE TABLE IF NOT EXISTS final_fields (
    consultation_id TEXT NOT NULL,
    field_key TEXT NOT NULL,
    text TEXT NOT NULL,
    anchor_segment_ids TEXT NOT NULL,
    PRIMARY KEY (consultation_id, field_key)
);
"""

#: 患者信息列（T4 加入）。SQLite 的 CREATE TABLE IF NOT EXISTS 不会给旧库补列，
#: init_schema 里按此清单做增量迁移。
_PATIENT_COLUMNS = ("patient_name", "patient_gender", "patient_age")

#: 状态可见性一处裁决：初稿快照与工作副本在 draft_ready/finalized 可见；
#: 定稿仅 finalized 可见（导出 PDF 的前置校验同此口径）。详情载荷组装
#: （get_consultation）与服务层导出门（service.export_pdf）共用，不再三份声明。
DRAFT_VISIBLE_STATUSES = frozenset(
    {ConsultationStatus.DRAFT_READY.value, ConsultationStatus.FINALIZED.value}
)
FINAL_VISIBLE_STATUSES = frozenset({ConsultationStatus.FINALIZED.value})


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """给 T4 之前创建的旧库补患者信息列（CREATE TABLE IF NOT EXISTS 不会改已有表）。"""
    columns = {row["name"] for row in conn.execute('PRAGMA table_info("consultations")')}
    for column in _PATIENT_COLUMNS:
        if column not in columns:
            conn.execute(f"ALTER TABLE consultations ADD COLUMN {column} TEXT")


class Database:
    """SQLite 访问层。每次操作独立短连接，线程安全，适合后台任务并发写入。"""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def init_schema(self) -> None:
        with _connect(self._db_path) as conn:
            conn.executescript(_SCHEMA)
            _migrate(conn)
            # 旧库（T3 前无工作副本表）迁移：初稿就绪但从未物化工作副本的问诊，
            # 用初稿快照补齐一份，保证可编辑。
            conn.execute(
                "INSERT INTO draft_working_fields (consultation_id, field_key, text, anchor_segment_ids) "
                "SELECT d.consultation_id, d.field_key, d.text, d.anchor_segment_ids "
                "FROM draft_fields d "
                "WHERE NOT EXISTS ("
                "  SELECT 1 FROM draft_working_fields w WHERE w.consultation_id = d.consultation_id)"
            )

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
                "SELECT id, status, audio_file_name, error_message, "
                "patient_name, patient_gender, patient_age, created_at "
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
            draft_rows = self._field_rows(conn, "draft_fields", consultation_id)
            working_rows = self._field_rows(conn, "draft_working_fields", consultation_id)
            final_rows = self._field_rows(conn, "final_fields", consultation_id)
        status = row["status"]
        record = dict(row)
        record["patient"] = {
            "name": record.pop("patient_name"),
            "gender": record.pop("patient_gender"),
            "age": record.pop("patient_age"),
        }
        record["segments"] = [dict(seg) for seg in segments]
        # 可见性经一处裁决：初稿快照（系统首次生成，不可变）与当前工作副本
        # （表单编辑内容）同为 draft_ready/finalized 可见；定稿仅 finalized 可见
        record["draft"] = self._fields_payload(draft_rows, status, visible=DRAFT_VISIBLE_STATUSES)
        record["working_draft"] = self._fields_payload(
            working_rows, status, visible=DRAFT_VISIBLE_STATUSES
        )
        record["final"] = self._fields_payload(
            final_rows, status, visible=FINAL_VISIBLE_STATUSES
        )
        return record

    @staticmethod
    def _field_rows(conn: sqlite3.Connection, table: str, consultation_id: str) -> list:
        return conn.execute(
            f"SELECT field_key, text, anchor_segment_ids FROM {table} "
            "WHERE consultation_id = ?",
            (consultation_id,),
        ).fetchall()

    @staticmethod
    def _fields_payload(rows: list, status: str, *, visible: frozenset) -> dict | None:
        """按状态可见性组装 8 字段载荷；无行的字段即"对话未提及"或"已清空"（null）。"""
        if status not in visible:
            return None
        fields = {key: None for key in DRAFT_FIELD_KEYS}
        for row in rows:
            fields[row["field_key"]] = {
                "text": row["text"],
                "anchor_segment_ids": json.loads(row["anchor_segment_ids"]),
            }
        return fields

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
            self._transition(
                conn,
                consultation_id,
                from_status=ConsultationStatus.PENDING,
                to_status=ConsultationStatus.TRANSCRIBING,
            )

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
            self._transition(
                conn,
                consultation_id,
                from_status=ConsultationStatus.TRANSCRIBING,
                to_status=ConsultationStatus.TRANSCRIBED,
            )
            conn.execute(
                "DELETE FROM transcript_segments WHERE consultation_id = ?", (consultation_id,)
            )
            conn.executemany(
                "INSERT INTO transcript_segments "
                "(consultation_id, idx, speaker, start_ms, end_ms, text) VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )

    def fail_transcription(self, consultation_id: str, message: str) -> None:
        """状态机流转：transcribing → failed，记录中文错误信息。

        兜底路径 required=False：状态已被并发改走时不覆盖他方状态、也不报错。
        """
        with _connect(self._db_path) as conn:
            self._transition(
                conn,
                consultation_id,
                from_status=ConsultationStatus.TRANSCRIBING,
                to_status=ConsultationStatus.FAILED,
                error_message=message,
                required=False,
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
            self._transition(
                conn,
                consultation_id,
                from_status=ConsultationStatus.TRANSCRIBED,
                to_status=ConsultationStatus.EXTRACTING,
            )

    def save_draft(self, consultation_id: str, draft: Draft) -> None:
        """状态机流转：extracting → draft_ready，并落库初稿字段（同一事务）。

        每个非空字段一行（字段级存储，支撑 T4 字段级编辑与定稿）；
        对话未提及的字段不落行，读取时补 null。
        初稿快照（draft_fields）与当前工作副本（draft_working_fields）同时写入：
        快照此后不可变，编辑只改工作副本。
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
            self._transition(
                conn,
                consultation_id,
                from_status=ConsultationStatus.EXTRACTING,
                to_status=ConsultationStatus.DRAFT_READY,
            )
            for table in ("draft_fields", "draft_working_fields"):
                conn.execute(
                    f"DELETE FROM {table} WHERE consultation_id = ?", (consultation_id,)
                )
                conn.executemany(
                    f"INSERT INTO {table} (consultation_id, field_key, text, anchor_segment_ids) "
                    "VALUES (?, ?, ?, ?)",
                    rows,
                )

    def update_working_field(self, consultation_id: str, field_key: str, text: str) -> dict | None:
        """编辑当前工作副本的单个字段（仅 draft_ready 态）。

        非空文本 upsert（已有行保留原锚点，手填字段锚点为空）；
        空文本删除该行（字段恢复"对话未提及"）。初稿快照不受影响。
        返回编辑后的字段值（删行时为 None）。
        """
        normalized = text.strip()
        with _connect(self._db_path) as conn:
            self._require_status(conn, consultation_id, ConsultationStatus.DRAFT_READY, "编辑病历字段")
            if not normalized:
                conn.execute(
                    "DELETE FROM draft_working_fields "
                    "WHERE consultation_id = ? AND field_key = ?",
                    (consultation_id, field_key),
                )
                return None
            conn.execute(
                "INSERT INTO draft_working_fields (consultation_id, field_key, text, anchor_segment_ids) "
                "VALUES (?, ?, ?, '[]') "
                "ON CONFLICT (consultation_id, field_key) DO UPDATE SET text = excluded.text",
                (consultation_id, field_key, normalized),
            )
            row = conn.execute(
                "SELECT anchor_segment_ids FROM draft_working_fields "
                "WHERE consultation_id = ? AND field_key = ?",
                (consultation_id, field_key),
            ).fetchone()
        return {"text": normalized, "anchor_segment_ids": json.loads(row["anchor_segment_ids"])}

    def update_patient(
        self, consultation_id: str, *, name: str | None, gender: str | None, age: str | None
    ) -> dict:
        """手填患者信息（问诊级元数据，不参与抽取，随病历保存）。

        定稿（finalized）后锁定：患者信息会进入导出 PDF，定稿后不可再改。
        """
        with _connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT status FROM consultations WHERE id = ?", (consultation_id,)
            ).fetchone()
            if row is None:
                raise KeyError(consultation_id)
            if row["status"] == ConsultationStatus.FINALIZED.value:
                raise InvalidStatusError(
                    f"问诊当前状态为 {row['status']}，修改患者信息仅在定稿前允许"
                )
            conn.execute(
                "UPDATE consultations SET patient_name = ?, patient_gender = ?, patient_age = ? "
                "WHERE id = ?",
                (name, gender, age, consultation_id),
            )
        return {"name": name, "gender": gender, "age": age}

    @staticmethod
    def _transition(
        conn: sqlite3.Connection,
        consultation_id: str,
        *,
        from_status: ConsultationStatus,
        to_status: ConsultationStatus,
        error_message: str | None = None,
        required: bool = True,
        gated: bool = False,
    ) -> None:
        """统一迁移入口：合法迁移表 _LEGAL_TRANSITIONS 的唯一执行点。

        迁移对 (from, to) 必须在表内（表外组合是编程错误，ValueError）；
        动作名（报错口径）取自表数据，调用方不再自带。两种拒绝方式：
        - gated=True（HTTP 触发的迁移，目前仅定稿）：先查后改——问诊不存在
          → KeyError（HTTP 404）；状态不符 → InvalidStatusError（HTTP 409，
          报错口径与 _require_status 同形）；随后仍以条件 UPDATE 落盘。
        - gated=False（后台任务迁移）：条件 UPDATE，rowcount≠1 且 required=True
          视为状态被并发改走，抛 RuntimeError；required=False 为失败兜底
          ——不覆盖他方状态、也不报错。
        """
        spec = _LEGAL_TRANSITIONS.get((from_status, to_status))
        if spec is None:
            raise ValueError(
                f"非法状态迁移：{from_status.value} → {to_status.value} 不在合法迁移表中"
            )
        if gated:
            row = conn.execute(
                "SELECT status FROM consultations WHERE id = ?", (consultation_id,)
            ).fetchone()
            if row is None:
                raise KeyError(consultation_id)
            if row["status"] != from_status.value:
                raise InvalidStatusError(
                    f"问诊当前状态为 {row['status']}，{spec.action}仅在 "
                    f"{from_status.value} 状态下允许"
                )
        if error_message is None:
            cur = conn.execute(
                "UPDATE consultations SET status = ? WHERE id = ? AND status = ?",
                (to_status.value, consultation_id, from_status.value),
            )
        else:
            cur = conn.execute(
                "UPDATE consultations SET status = ?, error_message = ? "
                "WHERE id = ? AND status = ?",
                (to_status.value, error_message, consultation_id, from_status.value),
            )
        if required and cur.rowcount != 1:
            raise RuntimeError(
                f"问诊 {consultation_id} 不处于 {from_status.value} 状态，无法{spec.action}"
            )

    @staticmethod
    def _require_status(
        conn: sqlite3.Connection,
        consultation_id: str,
        expected: ConsultationStatus,
        action: str,
    ) -> None:
        row = conn.execute(
            "SELECT status FROM consultations WHERE id = ?", (consultation_id,)
        ).fetchone()
        if row is None:
            raise KeyError(consultation_id)
        if row["status"] != expected.value:
            raise InvalidStatusError(
                f"问诊当前状态为 {row['status']}，{action}仅在 {expected.value} 状态下允许"
            )

    def finalize_consultation(self, consultation_id: str) -> None:
        """状态机流转：draft_ready → finalized，把当前工作副本冻结为定稿（同一事务）。

        迁移经统一入口 _transition（gated）：问诊不存在 → KeyError（HTTP 404）；
        非 draft_ready → InvalidStatusError（HTTP 409，口径不变）。
        定稿内容（final_fields）= 医生编辑后的最终版本；初稿快照（draft_fields）不动。
        """
        with _connect(self._db_path) as conn:
            self._transition(
                conn,
                consultation_id,
                from_status=ConsultationStatus.DRAFT_READY,
                to_status=ConsultationStatus.FINALIZED,
                gated=True,
            )
            conn.execute(
                "DELETE FROM final_fields WHERE consultation_id = ?", (consultation_id,)
            )
            conn.execute(
                "INSERT INTO final_fields (consultation_id, field_key, text, anchor_segment_ids) "
                "SELECT consultation_id, field_key, text, anchor_segment_ids "
                "FROM draft_working_fields WHERE consultation_id = ?",
                (consultation_id,),
            )

    def get_diff(self, consultation_id: str) -> list[dict]:
        """初稿与定稿的字段级差异：只返回文本真正变化的字段（改前/改后）。"""
        with _connect(self._db_path) as conn:
            self._require_status(
                conn, consultation_id, ConsultationStatus.FINALIZED, "查看初稿与定稿的差异"
            )
            draft_rows = self._field_rows(conn, "draft_fields", consultation_id)
            final_rows = self._field_rows(conn, "final_fields", consultation_id)
        draft_text = {row["field_key"]: row["text"] for row in draft_rows}
        final_text = {row["field_key"]: row["text"] for row in final_rows}
        return [
            {
                "field_key": key,
                "draft_text": draft_text.get(key),
                "final_text": final_text.get(key),
            }
            for key in DRAFT_FIELD_KEYS
            if draft_text.get(key) != final_text.get(key)
        ]

    def fail_extraction(self, consultation_id: str, message: str) -> None:
        """状态机流转：extracting → failed，记录中文错误信息。

        兜底路径 required=False：状态已被并发改走时不覆盖他方状态、也不报错。
        """
        with _connect(self._db_path) as conn:
            self._transition(
                conn,
                consultation_id,
                from_status=ConsultationStatus.EXTRACTING,
                to_status=ConsultationStatus.FAILED,
                error_message=message,
                required=False,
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
