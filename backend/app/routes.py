from __future__ import annotations

from fastapi import APIRouter, Request

api_router = APIRouter(prefix="/api")


@api_router.get("/consultations")
def list_consultations(request: Request):
    return request.app.state.db.list_consultations()
