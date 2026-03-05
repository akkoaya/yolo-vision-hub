from __future__ import annotations

import os
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.api.deps import require_role

router = APIRouter(prefix="/export", tags=["export"])


class ExportJobCreateRequest(BaseModel):
    experiment_id: int = Field(gt=0)
    format: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


@router.post("/jobs", status_code=202)
async def create_export_job(
    payload: ExportJobCreateRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    user=Depends(require_role("admin", "trainer")),  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    from app.services.export_service import create_export_job

    settings = request.app.state.settings
    try:
        job = await create_export_job(
            settings,
            experiment_id=payload.experiment_id,
            format=payload.format,
            params=payload.params,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    from app.services.audit_log_service import create_audit_log

    background_tasks.add_task(
        create_audit_log,
        settings,
        user_id=int(user.id),
        action_type="export.create_job",
        details={"job_id": int(job.job_id), "experiment_id": int(payload.experiment_id), "format": payload.format},
    )
    return {"job_id": job.job_id, "task_id": job.task_id, "status": job.status}


@router.get("/jobs")
async def list_export_jobs(
    request: Request,
    experiment_id: int | None = None,
    page: int = 1,
    page_size: int = 20,
    _user=Depends(require_role("admin", "trainer", "readonly")),  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    from app.services.export_service import list_exports

    settings = request.app.state.settings
    return await list_exports(settings, experiment_id=experiment_id, page=page, page_size=page_size)


@router.get("/jobs/{job_id}")
async def get_export_job(
    job_id: int,
    request: Request,
    _user=Depends(require_role("admin", "trainer", "readonly")),  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    from app.services.export_service import get_export_status

    settings = request.app.state.settings
    try:
        return await get_export_status(settings, job_id=job_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.get("/jobs/{job_id}/download")
async def download_export(
    job_id: int,
    request: Request,
    background_tasks: BackgroundTasks,
    user=Depends(require_role("admin", "trainer", "readonly")),  # type: ignore[no-untyped-def]
) -> FileResponse:
    from app.services.export_service import get_download_path

    settings = request.app.state.settings
    try:
        path = await get_download_path(settings, job_id=job_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e

    from app.services.audit_log_service import create_audit_log

    background_tasks.add_task(
        create_audit_log,
        settings,
        user_id=int(user.id),
        action_type="export.download",
        details={"job_id": int(job_id)},
    )
    return FileResponse(path=path, filename=os.path.basename(path))
