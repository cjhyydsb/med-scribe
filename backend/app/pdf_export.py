"""定稿病历的 PDF 渲染（服务端，ReportLab + Windows 系统中文字体）。

选型说明：WeasyPrint 在 Windows 依赖 GTK 运行时、安装易失败，故用纯 Python 的
ReportLab；中文字体取本机系统字体（微软雅黑等，ttc 需 subfontIndex），
PDF 内嵌字体子集，离线可用（不下载任何云资源）。

版式：通用门诊病历——页眉机构名占位、患者信息区（姓名/性别/年龄，未填显示
"未填写"）、8 字段按门(急)诊病历标准顺序（每字段标签加粗 + 内容，空字段显示
"对话未提及"，与界面一致）、落款日期（问诊建档日期）。
"""

from __future__ import annotations

import io
import os
from datetime import datetime
from pathlib import Path

from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer

from app.extraction import DRAFT_FIELD_KEYS

#: 机构名占位（单诊所试点，尚未接入机构配置）。
ORG_PLACEHOLDER = "××诊所"

#: 8 字段键 → 中文名（顺序即 DRAFT_FIELD_KEYS，门(急)诊病历标准顺序）。
FIELD_LABELS: dict[str, str] = {
    "chief_complaint": "主诉",
    "present_illness": "现病史",
    "past_history": "既往史",
    "allergy_history": "过敏史",
    "physical_examination": "查体",
    "auxiliary_examination": "辅助检查",
    "diagnosis": "诊断",
    "treatment_plan": "处理意见",
}

#: 常规/加粗字体候选（路径, ttc 子字体索引；ttf 为 None），按序取第一个存在的。
_FONT_DIRS = (
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
    Path.home() / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts",
)
_REGULAR_CANDIDATES = (
    ("msyh.ttc", 0),  # 微软雅黑
    ("simsun.ttc", 0),  # 宋体
    ("simhei.ttf", None),  # 黑体
    ("Deng.ttf", None),  # 等线
)
_BOLD_CANDIDATES = (
    ("msyhbd.ttc", 0),  # 微软雅黑粗体
    ("simhei.ttf", None),  # 黑体（无粗体时用黑体代替）
)

_fonts_registered: tuple[str, str] | None = None


def _find_font(candidates: tuple[tuple[str, int | None], ...]) -> Path | None:
    for filename, _ in candidates:
        for directory in _FONT_DIRS:
            path = directory / filename
            if path.is_file():
                return path
    return None


def _register_ttf(name: str, path: Path, subfont_index: int | None) -> None:
    if subfont_index is None:
        pdfmetrics.registerFont(TTFont(name, str(path)))
    else:
        pdfmetrics.registerFont(TTFont(name, str(path), subfontIndex=subfont_index))


def _ensure_fonts() -> tuple[str, str]:
    """注册常规/加粗中文字体（每进程一次），返回 (常规字体名, 加粗字体名)。"""
    global _fonts_registered
    if _fonts_registered is not None:
        return _fonts_registered
    regular_path = _find_font(_REGULAR_CANDIDATES)
    if regular_path is None:
        raise RuntimeError(
            "未在系统中找到可用的中文字体（已尝试 "
            + "、".join(name for name, _ in _REGULAR_CANDIDATES)
            + "），无法渲染 PDF"
        )
    regular = "MedRecordCJK"
    index = dict(_REGULAR_CANDIDATES)[regular_path.name]
    _register_ttf(regular, regular_path, index)

    bold_path = _find_font(_BOLD_CANDIDATES)
    if bold_path is not None:
        bold = "MedRecordCJK-Bold"
        _register_ttf(bold, bold_path, dict(_BOLD_CANDIDATES)[bold_path.name])
    else:
        bold = regular
    # 让 Paragraph 的 <b> 标签映射到加粗字体
    registerFontFamily(regular, normal=regular, bold=bold, italic=regular, boldItalic=bold)
    _fonts_registered = (regular, bold)
    return _fonts_registered


def _format_date(created_at: str) -> str:
    """问诊建档时间（UTC ISO）转本地日期，中文格式。"""
    try:
        local = datetime.fromisoformat(created_at).astimezone()
    except ValueError:
        return created_at
    return f"{local.year}年{local.month}月{local.day}日"


def render_medical_record_pdf(record: dict) -> bytes:
    """把定稿问诊详情渲染为通用门诊病历版式的 PDF，返回 PDF 字节。

    record 为 GET /api/consultations/{id} 的详情（finalized 态）：
    使用 final（定稿 8 字段）+ patient（姓名/性别/年龄）+ created_at（落款日期）。
    """
    regular, _bold = _ensure_fonts()

    title_style = ParagraphStyle(
        "title", fontName=regular, fontSize=16, leading=22, alignment=TA_CENTER
    )
    patient_style = ParagraphStyle(
        "patient", fontName=regular, fontSize=11, leading=18
    )
    field_style = ParagraphStyle(
        "field", fontName=regular, fontSize=11, leading=18, wordWrap="CJK"
    )
    date_style = ParagraphStyle(
        "date", fontName=regular, fontSize=11, leading=18, alignment=TA_RIGHT
    )

    patient = record["patient"]
    patient_line = "姓名：{name}　　性别：{gender}　　年龄：{age}".format(
        name=patient["name"] or "未填写",
        gender=patient["gender"] or "未填写",
        age=patient["age"] or "未填写",
    )

    story = [
        Paragraph(f"{ORG_PLACEHOLDER} 门诊病历", title_style),
        Spacer(1, 4 * mm),
        HRFlowable(width="100%", thickness=0.8),
        Spacer(1, 4 * mm),
        Paragraph(patient_line, patient_style),
        Spacer(1, 2 * mm),
        HRFlowable(width="100%", thickness=0.5),
        Spacer(1, 4 * mm),
    ]
    final = record["final"] or {}
    for key in DRAFT_FIELD_KEYS:
        label = FIELD_LABELS[key]
        value = final.get(key)
        content = value["text"] if value is not None else "对话未提及"
        story.append(Paragraph(f"<b>{label}：</b>{content}", field_style))
        story.append(Spacer(1, 3 * mm))
    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph(f"日期：{_format_date(record['created_at'])}", date_style))

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=f"{ORG_PLACEHOLDER} 门诊病历",
    )
    doc.build(story)
    return buf.getvalue()


def export_filename(record: dict) -> str:
    """导出文件名：门诊病历-患者姓名（未填时用音频文件名去扩展名）。"""
    name = record["patient"]["name"]
    if not name:
        name = Path(record["audio_file_name"]).stem or "未命名"
    return f"门诊病历-{name}.pdf"
