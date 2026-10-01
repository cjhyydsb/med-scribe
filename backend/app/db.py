from __future__ import annotations

from pathlib import Path


class Database:
    """SQLite 访问层。每次操作独立短连接，线程安全，适合后台任务并发写入。"""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def init_schema(self) -> None:
        pass

    def list_consultations(self) -> list[dict]:
        return []
