"""评测产物的共享小工具：确定性 JSON 落盘与 markdown 报告出口（惯例单处定义）。

run / score / sample 此前各自手写 `_dump` 与 `_md_cell`（且 None 渲染两套口径：
run.py 渲染为空串、score.py 渲染为「（null）」），收敛到本模块统一
（code review F6）。None 统一渲染为「（null）」：评分明细中 null 语义
（对话未提及，ADR-0004）与空字符串含义不同，显式标注比空白单元格可读。

票 #40（spec #31）把四个报告渲染器（跑批报告 evals.run / 第一口径评分
evals.score / 第二口径评分 evals.score_semantic / 核验门 evals.verify_gate）
手抄的表格惯例收敛进本模块（报告出口）一处，渲染器退化为数据声明：

- ``md_cell`` —— 单元格规整（竖线转义 / 换行折叠 / None→（null））
- ``pct`` —— 百分比单元（None→「—」，一位小数；此前两评分 CLI 各抄一份
  逐字节相同的 ``_pct``）
- ``md_row`` / ``md_table`` —— 数据行与表格块（表头 + ``|---|`` 分隔行 +
  数据行；零数据行追加空表哨兵，文案可声明，列数自适应——此前四个渲染器
  按各自列数手抄哨兵行字面量）
- ``md_title`` / ``md_section`` / ``md_bullets`` —— 报告头（``# 标题`` +
  空行 + 要点 + 空行）与分节（``## 节`` + 空行 + 内容 + 空行）的空行纪律

产物逐字节口径：惯例收敛是纯收敛——既有四类报告产物逐字节不变，回归钉见
backend/tests/test_eval_render_layer.py（冻结母版）。
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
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


def pct(value: float | None) -> str:
    """百分比单元：None（不评/无值）→「—」，其余一位小数百分比（如 85.2%）。"""
    return "—" if value is None else f"{value:.1%}"


def md_row(cells: Iterable[object]) -> str:
    """表格数据行：单元格一律经 md_cell 规整；非空单元格两侧单空格，
    空单元格为单空隙（``| |``——空串留白列在既有产物中恒为此形态）。"""
    parts = [f" {text} " if (text := md_cell(cell)) else " " for cell in cells]
    return "|" + "|".join(parts) + "|"


#: 空表哨兵的默认文案（核验门判定明细声明「（无非空字段）」，其余表用默认）。
EMPTY_TABLE_LABEL = "（无）"


def md_table(
    headers: Sequence[object],
    rows: Iterable[Iterable[object]],
    *,
    empty_label: str = EMPTY_TABLE_LABEL,
) -> list[str]:
    """表格块：表头行 + ``|---|`` 分隔行 + 数据行；零数据行时追加空表哨兵行。

    哨兵 = 首格 ``empty_label`` 文案 + 其余列空补齐（列数自适应）——空表也
    保持表格形态，人工过目时不与漏渲染混淆。"""
    rows = [list(row) for row in rows]
    lines = [md_row(headers), "|" + "---|" * len(headers)]
    lines += [md_row(row) for row in rows]
    if not rows:
        lines.append(md_row([empty_label] + [""] * (len(headers) - 1)))
    return lines


def md_bullets(items: Iterable[str]) -> list[str]:
    """要点列表行：「- 」前缀是出口惯例，声明方只给文案。"""
    return [f"- {item}" for item in items]


def md_title(title: str, bullets: Iterable[str] = ()) -> list[str]:
    """报告头惯例：``# 标题`` + 空行 + 要点列表 + 空行（无要点则不带尾空行）。"""
    bullets = list(bullets)
    lines = [f"# {title}", ""]
    if bullets:
        lines += [*md_bullets(bullets), ""]
    return lines


def md_section(heading: str, content: Iterable[str]) -> list[str]:
    """分节惯例：``## 节标题`` + 空行 + 内容行 + 空行（内容块由声明方组合）。"""
    return [f"## {heading}", "", *content, ""]
