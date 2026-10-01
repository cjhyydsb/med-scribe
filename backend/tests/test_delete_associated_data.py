"""删除问诊的关联数据清理：Database 层契约。"""

from __future__ import annotations

import sqlite3

from app.config import AppConfig
from app.db import Database


def test_delete_cleans_all_consultation_linked_tables(tmp_path):
    """删除问诊时清理所有含 consultation_id 列的关联表（如后续票据加入的病历表）。"""
    config = AppConfig(db_path=tmp_path / "test.db", audio_dir=tmp_path / "audio")
    db = Database(config.db_path)
    db.init_schema()
    # 模拟后续票据（T3 病历初稿）加入的关联表
    with sqlite3.connect(config.db_path) as conn:
        conn.execute(
            "CREATE TABLE record_drafts ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "consultation_id TEXT NOT NULL, "
            "content TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO record_drafts (consultation_id, content) VALUES ('c1', '主诉：发热两天')"
        )

    db.insert_consultation(
        consultation_id="c1",
        audio_file_name="问诊.wav",
        audio_path=tmp_path / "c1.wav",
    )

    assert db.delete_consultation("c1") == str(tmp_path / "c1.wav")

    with sqlite3.connect(config.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM consultations").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM transcript_segments").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM record_drafts").fetchone()[0] == 0


def test_delete_missing_consultation_returns_none(tmp_path):
    config = AppConfig(db_path=tmp_path / "test.db", audio_dir=tmp_path / "audio")
    db = Database(config.db_path)
    db.init_schema()

    assert db.delete_consultation("not-exist") is None
