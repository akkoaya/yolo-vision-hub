from __future__ import annotations

from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.deps import require_role

router = APIRouter(prefix="/training", tags=["training"])


class TrainingJobCreateRequest(BaseModel):
    model: str
    task: str
    dataset: str
    device: str = "cpu"
    params: dict[str, Any] = Field(default_factory=dict)
    swanlab: dict[str, Any] | None = None


@router.post("/jobs", status_code=202)
async def create_job(
    payload: TrainingJobCreateRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    user=Depends(require_role("admin", "trainer")),  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    from app.services.training_service import create_training_job

    settings = request.app.state.settings
    try:
        job = await create_training_job(
            settings,
            model=payload.model,
            task=payload.task,
            dataset=payload.dataset,
            device=payload.device,
            params=payload.params,
            swanlab=payload.swanlab,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    from app.services.audit_log_service import create_audit_log

    background_tasks.add_task(
        create_audit_log,
        settings,
        user_id=int(user.id),
        action_type="training.start",
        details={
            "job_id": int(job.job_id),
            "task_id": str(job.task_id),
            "model": payload.model,
            "task": payload.task,
            "dataset": payload.dataset,
            "device": payload.device,
        },
    )
    return {"job_id": job.job_id, "task_id": job.task_id, "status": job.status}


@router.get("/jobs")
async def list_jobs(
    request: Request,
    page: int = 1,
    page_size: int = 20,
    _user=Depends(require_role("admin", "trainer", "readonly")),  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    from app.services.training_service import list_jobs

    settings = request.app.state.settings
    return await list_jobs(settings, page=page, page_size=page_size)


@router.get("/jobs/{job_id}")
async def get_job(
    job_id: int,
    request: Request,
    _user=Depends(require_role("admin", "trainer", "readonly")),  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    from app.services.training_service import get_job

    settings = request.app.state.settings
    try:
        return await get_job(settings, job_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.post("/jobs/{job_id}/cancel", status_code=202)
async def cancel_job(
    job_id: int,
    request: Request,
    background_tasks: BackgroundTasks,
    user=Depends(require_role("admin", "trainer")),  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    from app.services.training_service import cancel_job

    settings = request.app.state.settings
    res = await cancel_job(settings, job_id=job_id)

    from app.services.audit_log_service import create_audit_log

    background_tasks.add_task(
        create_audit_log,
        settings,
        user_id=int(user.id),
        action_type="training.cancel",
        details={"job_id": int(job_id)},
    )
    return res


@router.post("/jobs/{job_id}/resume", status_code=202)
async def resume_job(
    job_id: int,
    request: Request,
    background_tasks: BackgroundTasks,
    user=Depends(require_role("admin", "trainer")),  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    from app.services.training_service import resume_job

    settings = request.app.state.settings
    try:
        res = await resume_job(settings, job_id=job_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e

    from app.services.audit_log_service import create_audit_log

    background_tasks.add_task(
        create_audit_log,
        settings,
        user_id=int(user.id),
        action_type="training.resume",
        details={"job_id": int(job_id)},
    )
    return res
