"""定稿病历的 PDF 渲染（服务端，ReportLab + 本机系统中文字体，双档发现）。

双档字体发现（不向仓库内置任何字体文件，两档都取本机系统字体，ADR-0003）：
- 部署档 Windows（诊室机）：微软雅黑等系统字体，候选与优先序固定不变；
- 开发档 Linux：系统字体目录递归发现常见中文字体（Noto Sans CJK / 文泉驿 /
  Droid Fallback）。部分发行版的 NotoSansCJK-*.ttc 为 CFF 轮廓，ReportLab
  无法内嵌——注册失败的候选自动跳过，继续找下一个。
- Droid Sans Fallback 只含 CJK 字形（无拉丁/数字），落到此类主字体时另发现
  一个拉丁伴随字体（Noto Sans / DejaVu / Liberation），按字符把主字体缺的
  字（年龄数字、"发烧3天"的数字、页眉"×"等）改走伴随字体渲染，避免缺字方块。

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
from reportlab.pdfbase.ttfonts import TTFError, TTFont
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer

from app.contracts import draft_field_labels
from app.extraction import DRAFT_FIELD_KEYS

#: 机构名占位（单诊所试点，尚未接入机构配置）。
ORG_PLACEHOLDER = "××诊所"

#: 8 字段键 → 中文名（顺序即 DRAFT_FIELD_KEYS，门(急)诊病历标准顺序）：
#: 契约 schema 字段 description 派生（ADR-0008 唯一源），不手抄映射。
FIELD_LABELS: dict[str, str] = draft_field_labels()

#: 部署档 Windows 字体目录（平铺直配，不带子目录）。
WINDOWS_FONT_DIRS = (
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
    Path.home() / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts",
)
#: 开发档 Linux 系统字体目录（递归搜索——系统字体多在 truetype/、opentype/ 等子目录）。
LINUX_FONT_DIRS = (
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path.home() / ".local" / "share" / "fonts",
    Path.home() / ".fonts",
)

#: 常规字体候选（文件名, ttc 子字体索引；ttf 为 None），按序取第一个「存在且能注册」的：
#: 先部署档 Windows（优先序不变：微软雅黑→宋体→黑体→等线），后开发档 Linux 三族
#: （Noto Sans CJK→文泉驿→Droid Fallback）。
REGULAR_CANDIDATES = (
    ("msyh.ttc", 0),  # Windows：微软雅黑
    ("simsun.ttc", 0),  # Windows：宋体
    ("simhei.ttf", None),  # Windows：黑体
    ("Deng.ttf", None),  # Windows：等线
    # NotoSansCJK .ttc 子字体序常见为 JP,KR,SC,TC,HK → SC=2；CFF 轮廓构建会注册
    # 失败，发现层自动跳下一候选（不靠文件名猜轮廓类型，注册试错为准）。
    ("NotoSansCJK-Regular.ttc", 2),  # Linux：Noto Sans CJK SC
    ("NotoSansSC-Regular.ttf", None),  # Linux：Noto Sans SC（TrueType 轮廓发布）
    ("wqy-microhei.ttc", 0),  # Linux：文泉驿微米黑
    ("wqy-zenhei.ttc", 0),  # Linux：文泉驿正黑
    ("DroidSansFallbackFull.ttf", None),  # Linux：Droid Fallback（只含 CJK 字形）
    ("DroidSansFallback.ttf", None),
)
#: 加粗候选：Windows 不变；Linux 独立粗体常缺，注册不到则回退常规体。
BOLD_CANDIDATES = (
    ("msyhbd.ttc", 0),  # Windows：微软雅黑粗体
    ("simhei.ttf", None),  # Windows：黑体（无粗体时用黑体代替）
    ("NotoSansCJK-Bold.ttc", 2),  # Linux（CFF 构建注册失败则回退常规体）
    ("NotoSansSC-Bold.ttf", None),
)
#: 拉丁伴随字体候选：主中文字体缺拉丁字形时（Droid Fallback 无拉丁/数字），
#: 主字体缺、伴随字体有的字符改走伴随字体；两字体都缺的维持原样。
LATIN_COMPANION_CANDIDATES = (
    ("NotoSans-Regular.ttf", None),
    ("DejaVuSans.ttf", None),
    ("LiberationSans-Regular.ttf", None),
)

#: 注册到 ReportLab 的逻辑字体名。
_REGULAR_NAME = "MedRecordCJK"
_BOLD_NAME = "MedRecordCJK-Bold"
_LATIN_COMPANION_NAME = "MedRecordLatin"

_fonts_registered: tuple[str, str, TTFont, TTFont | None] | None = None


def _iter_font_candidates(
    candidates: tuple[tuple[str, int | None], ...],
):
    """逐候选产出 (路径, 子字体索引)：候选序优先于目录序（Windows 候选先于 Linux）。"""
    for filename, subfont_index in candidates:
        for directory in WINDOWS_FONT_DIRS:
            path = directory / filename
            if path.is_file():
                yield path, subfont_index
        for directory in LINUX_FONT_DIRS:
            if not directory.is_dir():
                continue
            path = directory / filename
            if path.is_file():
                yield path, subfont_index
            else:
                # Linux 系统字体在子目录里（如 truetype/droid/、opentype/noto/），递归找
                for match in sorted(directory.rglob(filename)):
                    yield match, subfont_index


def _register_ttf(name: str, path: Path, subfont_index: int | None) -> None:
    if subfont_index is None:
        pdfmetrics.registerFont(TTFont(name, str(path)))
    else:
        pdfmetrics.registerFont(TTFont(name, str(path), subfontIndex=subfont_index))


def _register_first_available(
    name: str, candidates: tuple[tuple[str, int | None], ...]
) -> TTFont | None:
    """按序注册第一个「存在且能注册」的候选，返回注册后的字体对象。

    CFF 轮廓的字体（如多数发行版的 NotoSansCJK-*.ttc）在 TTFont 解析时抛
    TTFError（postscript outlines 不能内嵌）——跳过继续下一候选，发现层不因
    不可注册的候选而死。
    """
    for path, subfont_index in _iter_font_candidates(candidates):
        try:
            _register_ttf(name, path, subfont_index)
        except TTFError:
            continue
        return pdfmetrics.getFont(name)
    return None


def _covers(font: TTFont, ch: str) -> bool:
    return ord(ch) in font.face.charToGlyph


def _route_glyph_gaps(text: str, cjk_font: TTFont, latin_font: TTFont | None) -> str:
    """主中文字体缺字的连续片段改走拉丁伴随字体（Paragraph 内联 <font> 标签）。

    Droid Sans Fallback 类回退字体没有拉丁/数字字形，整段单字体会渲染出缺字
    方块；按字符分流——中文字体有的走中文字体，中文字体缺而伴随字体有的走伴随
    字体，两者都缺的维持原样（与单字体行为一致）。只对纯文本调用，含标记的
    字符串（如 <b> 标签）会把标记本身分流掉。
    """
    if latin_font is None:
        return text
    pieces: list[str] = []
    gap_run: list[str] = []

    def flush_gap() -> None:
        if gap_run:
            pieces.append(f'<font name="{_LATIN_COMPANION_NAME}">{"".join(gap_run)}</font>')
            gap_run.clear()

    for ch in text:
        if _covers(cjk_font, ch):
            flush_gap()
            pieces.append(ch)
        elif _covers(latin_font, ch):
            gap_run.append(ch)
        else:
            flush_gap()
            pieces.append(ch)
    flush_gap()
    return "".join(pieces)


def _ensure_fonts() -> tuple[str, str, TTFont, TTFont | None]:
    """注册常规/加粗中文字体与拉丁伴随字体（每进程一次）。

    返回 (常规字体名, 加粗字体名, 常规字体对象, 拉丁伴随字体对象或 None)；
    主字体不缺拉丁字形（Windows/文泉驿等）时不注册伴随字体，返回 None，
    渲染路径与单字体时代逐字节一致。
    """
    global _fonts_registered
    if _fonts_registered is not None:
        return _fonts_registered
    regular_font = _register_first_available(_REGULAR_NAME, REGULAR_CANDIDATES)
    if regular_font is None:
        raise RuntimeError(
            "未在系统中找到可用的中文字体（已尝试 "
            + "、".join(name for name, _ in REGULAR_CANDIDATES)
            + "），无法渲染 PDF"
        )
    bold_font = _register_first_available(_BOLD_NAME, BOLD_CANDIDATES)
    bold = _BOLD_NAME if bold_font is not None else _REGULAR_NAME
    # 主字体缺基本拉丁字形（Droid 类回退字体）时，配拉丁伴随字体按字符兜底
    latin_font = None
    if not (_covers(regular_font, "0") and _covers(regular_font, "A")):
        latin_font = _register_first_available(
            _LATIN_COMPANION_NAME, LATIN_COMPANION_CANDIDATES
        )
    # 让 Paragraph 的 <b> 标签映射到加粗字体
    registerFontFamily(
        _REGULAR_NAME, normal=_REGULAR_NAME, bold=bold, italic=_REGULAR_NAME, boldItalic=bold
    )
    _fonts_registered = (_REGULAR_NAME, bold, regular_font, latin_font)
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
    regular, _bold, cjk_font, latin_font = _ensure_fonts()

    def route(text: str) -> str:
        """中文字体缺字分流到拉丁伴随字体（主字体覆盖齐全时原样返回）。"""
        return _route_glyph_gaps(text, cjk_font, latin_font)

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
        Paragraph(route(f"{ORG_PLACEHOLDER} 门诊病历"), title_style),
        Spacer(1, 4 * mm),
        HRFlowable(width="100%", thickness=0.8),
        Spacer(1, 4 * mm),
        Paragraph(route(patient_line), patient_style),
        Spacer(1, 2 * mm),
        HRFlowable(width="100%", thickness=0.5),
        Spacer(1, 4 * mm),
    ]
    final = record["final"] or {}
    for key in DRAFT_FIELD_KEYS:
        label = FIELD_LABELS[key]
        value = final.get(key)
        content = value["text"] if value is not None else "对话未提及"
        story.append(Paragraph(f"<b>{label}：</b>{route(content)}", field_style))
        story.append(Spacer(1, 3 * mm))
    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph(route(f"日期：{_format_date(record['created_at'])}"), date_style))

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
