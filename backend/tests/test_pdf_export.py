"""PDF 导出测试（主缝：HTTP API，注入假 Transcriber 与假 Extractor）。

覆盖：仅定稿后可导出（200 且 body 为合法 PDF；未定稿 409；问诊不存在 404）、
版式内容（页眉机构名占位、患者信息、8 字段按门诊病历标准顺序、空值占位、落款日期）。
"""

from __future__ import annotations

import io

from urllib.parse import quote

from pypdf import PdfReader

from test_consultations_api import wav_bytes, wait_for_status
from test_edit_and_finalize import edit_field


def upload_and_wait_draft(client) -> str:
    upload = client.post(
        "/api/consultations",
        files={"file": ("问诊.wav", wav_bytes(), "audio/wav")},
    )
    cid = upload.json()["id"]
    wait_for_status(client, cid, {"draft_ready"})
    return cid


def finalize_with_patient(client) -> str:
    """带患者信息与一次字段编辑的定稿问诊（PDF 内容断言的基础数据）。"""
    cid = upload_and_wait_draft(client)
    client.put(
        f"/api/consultations/{cid}/patient",
        json={"name": "张三", "gender": "男", "age": "35"},
    )
    edit_field(client, cid, "past_history", "高血压病史5年，规律服用降压药")
    assert client.post(f"/api/consultations/{cid}/finalize").status_code == 200
    return cid


def export(client, cid):
    return client.get(f"/api/consultations/{cid}/export.pdf")


def pdf_text(body: bytes) -> str:
    return "".join(page.extract_text() for page in PdfReader(io.BytesIO(body)).pages)


def test_pdf_field_labels_share_contract_source():
    """PDF 字段中文名与契约同源（ADR-0008 唯一源）。

    相等性守卫：schema description 变更后任何重新手抄/滞后的映射都会在此分叉报警
    （不用 identity 断言——contracts 的 lru_cache 可被其他测试 cache_clear，
    返回对象不保证是同一个）。
    """
    import app.pdf_export as pdf_export
    from app.contracts import draft_field_labels

    assert pdf_export.FIELD_LABELS == draft_field_labels()


def test_export_after_finalize_returns_valid_pdf(make_client):
    with make_client() as client:
        cid = finalize_with_patient(client)
        resp = export(client, cid)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/pdf")
        assert resp.content[:5] == b"%PDF-"
        # inline 供浏览器预览，中文文件名按 RFC 5987 编码
        assert "inline" in resp.headers["content-disposition"]
        assert quote("门诊病历-张三") in resp.headers["content-disposition"]


def test_export_rejected_before_finalize(make_client):
    with make_client() as client:
        cid = upload_and_wait_draft(client)
        resp = export(client, cid)
        assert resp.status_code == 409
        detail = resp.json()["detail"]
        assert "finalized" in detail or "定稿" in detail


def test_export_unknown_consultation(make_client):
    with make_client() as client:
        resp = export(client, "not-exist")
        assert resp.status_code == 404
        assert resp.json()["detail"] == "问诊不存在"


def test_pdf_layout_header_patient_fields_order_and_placeholders(make_client):
    """版式：机构名占位页眉、患者信息、8 字段按门诊病历标准顺序、空值占位、落款日期。"""
    with make_client() as client:
        cid = finalize_with_patient(client)
        text = pdf_text(export(client, cid).content)

        # 页眉：机构名占位 + 文书名
        assert "××诊所" in text
        assert "门诊病历" in text
        # 患者信息区（姓名/性别/年龄）
        assert "张三" in text
        assert "男" in text
        assert "35" in text
        # 定稿内容：抽取的主诉 + 医生手填的既往史
        assert "咳嗽1周" in text
        assert "高血压病史5年，规律服用降压药" in text
        # 8 字段标签按门(急)诊病历标准顺序出现（位置严格递增）
        labels = ["主诉", "现病史", "既往史", "过敏史", "查体", "辅助检查", "诊断", "处理意见"]
        positions = [text.index(label) for label in labels]
        assert positions == sorted(positions), positions
        # 空字段显示"对话未提及"（与界面文案一致）
        assert "对话未提及" in text
        # 落款日期
        assert "日期：" in text


def test_pdf_placeholder_when_patient_info_missing(make_client):
    """未填患者信息时导出显示"未填写"占位，空字段仍为"对话未提及"。"""
    with make_client() as client:
        cid = upload_and_wait_draft(client)
        assert client.post(f"/api/consultations/{cid}/finalize").status_code == 200
        text = pdf_text(export(client, cid).content)
        assert "姓名：未填写" in text
        assert "对话未提及" in text
