"""evals.output 共享小工具测试：确定性 JSON 落盘 + markdown 单元格渲染（统一口径）。

run/score/sample 三处此前的手写 _dump 与 _md_cell 收敛到本模块（code review F6），
None 渲染口径统一为「（null）」。
"""

from __future__ import annotations

from pathlib import Path

from evals.output import dump_json, md_cell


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
