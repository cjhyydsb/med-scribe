"""评测产物的共享小工具：确定性 JSON 落盘与 markdown 表格单元格渲染。

run / score / sample 此前各自手写 `_dump` 与 `_md_cell`（且 None 渲染两套口径：
run.py 渲染为空串、score.py 渲染为「（null）」），收敛到本模块统一
（code review F6）。None 统一渲染为「（null）」：评分明细中 null 语义
（对话未提及，ADR-0004）与空字符串含义不同，显式标注比空白单元格可读。
"""

from __future__ import annotations

import json
import re
from pathlib import Path


def dump_json(path: Path, payload: dict) -> None:
    """确定性 JSON 落盘：UTF-8、无 ASCII 转义、两空格缩进、末尾换行（幂等）。"""
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def sanitize_tag(text: str) -> str:
    """模型名等自由文本 → 文件名安全段：非 [0-9A-Za-z._-] 折叠为连字符（code review 收敛,run/think_ab 共用）。"""
    return re.sub(r"[^0-9A-Za-z._-]+", "-", text).strip("-.")


def md_cell(text: object) -> str:
    """markdown 表格单元格：竖线转义、换行折叠为空格、None 显示为（null）。"""
    if text is None:
        return "（null）"
    return str(text).replace("|", "\\|").replace("\r", " ").replace("\n", " ")
