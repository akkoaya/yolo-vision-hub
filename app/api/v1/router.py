from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.auth import router as auth_router
from app.api.v1.audit_logs import router as audit_logs_router
from app.api.v1.export import router as export_router
from app.api.v1.inference import router as inference_router
from app.api.v1.projects import router as projects_router
from app.api.v1.system import router as system_router
from app.api.v1.training import router as training_router


api_router = APIRouter(prefix="/api/v1")

api_router.include_router(auth_router)
api_router.include_router(audit_logs_router)
api_router.include_router(projects_router)
api_router.include_router(training_router)
api_router.include_router(export_router)
api_router.include_router(inference_router)
api_router.include_router(system_router)
