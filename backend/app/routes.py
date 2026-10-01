from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response, UploadFile

from app.audio import AudioValidationError

api_router = APIRouter(prefix="/api")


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


@api_router.delete("/consultations/{consultation_id}", status_code=204)
def delete_consultation(consultation_id: str, request: Request):
    if not request.app.state.service.delete_consultation(consultation_id):
        raise HTTPException(status_code=404, detail="问诊不存在")
