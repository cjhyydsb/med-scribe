from __future__ import annotations

from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field

from app.audio import AudioValidationError
from app.db import InvalidStatusError
from app.extraction import DRAFT_FIELD_KEYS

api_router = APIRouter(prefix="/api")


class EditDraftFieldRequest(BaseModel):
    """字段级编辑请求：空文本表示清空该字段（恢复"对话未提及"）。"""

    text: str = Field(max_length=5000)


class PatientInfoRequest(BaseModel):
    """患者信息（问诊级元数据，手填，不参与抽取）；None 表示未填写。"""

    name: str | None = Field(default=None, max_length=100)
    gender: str | None = Field(default=None, max_length=20)
    age: str | None = Field(default=None, max_length=20)


@api_router.get("/consultations")
def list_consultations(request: Request):
    return request.app.state.db.list_consultations()


@api_router.post("/consultations", status_code=201)
def upload_consultation(request: Request, file: UploadFile, response: Response):
    try:
        record = request.app.state.service.create_from_upload(file)
    except AudioValidationError as exc:
        response.status_code = 400
        return {"detail": str(exc)}
    return record


@api_router.get("/consultations/{consultation_id}")
def get_consultation(consultation_id: str, request: Request):
    record = request.app.state.db.get_consultation(consultation_id)
    if record is None:
        raise HTTPException(status_code=404, detail="问诊不存在")
    return record


@api_router.put("/consultations/{consultation_id}/draft-fields/{field_key}")
def edit_draft_field(
    consultation_id: str, field_key: str, body: EditDraftFieldRequest, request: Request
):
    """编辑当前工作副本的单个病历字段（仅初稿就绪后、定稿前）。"""
    if field_key not in DRAFT_FIELD_KEYS:
        raise HTTPException(status_code=404, detail="未知的病历字段")
    try:
        value = request.app.state.service.edit_draft_field(
            consultation_id, field_key, body.text
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="问诊不存在")
    except InvalidStatusError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"field_key": field_key, "value": value}


@api_router.put("/consultations/{consultation_id}/patient")
def update_patient(consultation_id: str, body: PatientInfoRequest, request: Request):
    """手填患者姓名/性别/年龄（问诊级元数据，随病历保存；定稿后锁定）。"""
    try:
        patient = request.app.state.service.update_patient_info(
            consultation_id,
            name=body.name,
            gender=body.gender,
            age=body.age,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="问诊不存在")
    except InvalidStatusError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return patient


@api_router.post("/consultations/{consultation_id}/finalize")
def finalize_consultation(consultation_id: str, request: Request):
    """保存定稿：当前工作副本冻结为定稿，初稿快照原样留存。"""
    try:
        return request.app.state.service.finalize_consultation(consultation_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="问诊不存在")
    except InvalidStatusError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@api_router.get("/consultations/{consultation_id}/diff")
def get_diff(consultation_id: str, request: Request):
    """初稿与定稿的字段级差异：只列真正改动的字段（改前/改后）。"""
    try:
        changes = request.app.state.service.get_diff(consultation_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="问诊不存在")
    except InvalidStatusError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"changes": changes}


@api_router.get("/consultations/{consultation_id}/export.pdf")
def export_consultation_pdf(consultation_id: str, request: Request):
    """导出定稿病历 PDF（服务端渲染，通用门诊病历版式；仅定稿后允许）。"""
    try:
        filename, pdf_bytes = request.app.state.service.export_pdf(consultation_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="问诊不存在")
    except InvalidStatusError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    # inline 供浏览器预览；filename* 用 RFC 5987 编码中文文件名
    disposition = f"inline; filename=record.pdf; filename*=UTF-8''{quote(filename)}"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": disposition},
    )


@api_router.delete("/consultations/{consultation_id}", status_code=204)
def delete_consultation(consultation_id: str, request: Request):
    if not request.app.state.service.delete_consultation(consultation_id):
        raise HTTPException(status_code=404, detail="问诊不存在")
