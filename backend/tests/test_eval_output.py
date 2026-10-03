"""evals.output 共享小工具测试：确定性 JSON 落盘 + markdown 单元格渲染（统一口径）。

run/score/sample 三处此前的手写 _dump 与 _md_cell 收敛到本模块（code review F6），
None 渲染口径统一为「（null）」。票 #40 把四个报告渲染器的表格/百分比/空表
哨兵/分节惯例收敛进本模块（报告出口），单元口径在此锚定；渲染器整报告的
逐字节回归钉见 test_eval_render_layer.py。
"""

from __future__ import annotations

from pathlib import Path

from evals.output import dump_json, md_cell, md_row, md_section, md_table, md_title, pct


def test_dump_json_writes_deterministic_utf8(tmp_path: Path):
    path = tmp_path / "payload.json"
    dump_json(path, {"label": "主诉", "count": 1})
    assert path.read_text(encoding="utf-8") == '{\n  "label": "主诉",\n  "count": 1\n}\n'

    # 幂等：同载荷重复落盘逐字节一致（无时间戳、无 ASCII 转义）
    dump_json(path, {"label": "主诉", "count": 1})
    assert path.read_text(encoding="utf-8") == '{\n  "label": "主诉",\n  "count": 1\n}\n'


def test_md_cell_escapes_pipe_and_folds_newlines():
    assert md_cell("咳嗽三天了|晚上厉害\n还有点发烧。") == "咳嗽三天了\\|晚上厉害 还有点发烧。"
    assert md_cell("a\r\nb") == "a  b"
    assert md_cell(37.5) == "37.5"


def test_md_cell_renders_none_as_null_marker():
    """None 渲染统一为「（null）」：评分明细中 null 语义（对话未提及）与空串不同，
    显式标注比空白单元格可读（此前 run.py 空串 / score.py「（null）」两套口径）。"""
    assert md_cell(None) == "（null）"


# ---------- 票 #40：报告出口的数据声明惯例（单处定义的口径锚定） ----------


def test_pct_renders_none_as_dash_and_one_decimal_percent():
    """百分比单元：None（不评/无值）→「—」，其余一位小数百分比。

    此前 score.py 与 score_semantic.py 各抄一份逐字节相同的 ``_pct``。"""
    assert pct(None) == "—"
    assert pct(0.852) == "85.2%"
    assert pct(1.0) == "100.0%"
    assert pct(0) == "0.0%"


def test_md_row_pads_cells_and_keeps_empty_cell_single_space():
    """数据行：非空单元格两侧单空格；空单元格为单空隙（| |，非 |  |）。

    空串留白列（人工改判/待医生复核）在既有产物中恒为 ``| |`` 形态。"""
    assert md_row(["主诉", 3, None]) == "| 主诉 | 3 | （null） |"
    assert md_row(["a", "", "b"]) == "| a | | b |"
    assert md_row(["a|b"]) == "| a\\|b |"


def test_md_table_builds_header_separator_rows_and_sentinel():
    """表格块：表头 + |---| 分隔行 + 数据行；零数据行追加空表哨兵行。

    哨兵 = 首格文案 + 其余列空补齐（列数自适应），文案由渲染器声明
    （默认「（无）」，核验门判定明细声明「（无非空字段）」）。"""
    assert md_table(["字段", "命中"], [["主诉", 2], ["诊断", 1]]) == [
        "| 字段 | 命中 |",
        "|---|---|",
        "| 主诉 | 2 |",
        "| 诊断 | 1 |",
    ]
    assert md_table(["a", "b", "c"], []) == [
        "| a | b | c |",
        "|---|---|---|",
        "| （无） | | |",
    ]
    assert md_table(["a"], [], empty_label="（无非空字段）") == [
        "| a |",
        "|---|",
        "| （无非空字段） |",
    ]


def test_md_title_and_section_blank_line_conventions():
    """报告头与分节惯例：``# 标题`` + 空行 + 要点 + 空行；``## 节`` + 空行 + 内容 + 空行。"""
    assert md_title("评分 — run-test", ["数据来源：x", "样本：y"]) == [
        "# 评分 — run-test",
        "",
        "- 数据来源：x",
        "- 样本：y",
        "",
    ]
    assert md_title("t") == ["# t", ""]
    assert md_section("一、判定规则（口径）", ["- 通用：……"]) == [
        "## 一、判定规则（口径）",
        "",
        "- 通用：……",
        "",
    ]
