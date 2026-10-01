from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    """后端运行配置：SQLite 数据库路径与音频文件存储目录。"""

    db_path: Path
    audio_dir: Path
