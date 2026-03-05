from __future__ import annotations

from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.deps import require_role

router = APIRouter(prefix="/projects", tags=["projects"])


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str | None = Field(default=None, max_length=1024)


@router.post("", status_code=201)
async def create_project(
    payload: ProjectCreateRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    user=Depends(require_role("admin", "trainer")),  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    from app.services.project_service import create_project as create_project_svc

    settings = request.app.state.settings
    try:
        res = await create_project_svc(
            settings,
            owner_id=int(user.id),
            name=payload.name,
            description=payload.description,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    from app.services.audit_log_service import create_audit_log

    background_tasks.add_task(
        create_audit_log,
        settings,
        user_id=int(user.id),
        action_type="project.create",
        details={"project_id": int(res.project_id), "name": res.name},
    )
    return res.__dict__


@router.get("")
async def list_projects(
    request: Request,
    include_archived: bool = False,
    page: int = 1,
    page_size: int = 20,
    user=Depends(require_role("admin", "trainer", "readonly")),  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    from app.services.project_service import list_projects as list_projects_svc

    settings = request.app.state.settings
    return await list_projects_svc(
        settings,
        owner_id=int(user.id),
        include_archived=bool(include_archived),
        page=page,
        page_size=page_size,
    )


@router.get("/{project_id}")
async def get_project(
    project_id: int,
    request: Request,
    user=Depends(require_role("admin", "trainer", "readonly")),  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    from app.services.project_service import get_project as get_project_svc

    settings = request.app.state.settings
    try:
        res = await get_project_svc(settings, owner_id=int(user.id), project_id=int(project_id))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return res.__dict__


@router.post("/{project_id}/archive")
async def archive_project(
    project_id: int,
    request: Request,
    background_tasks: BackgroundTasks,
    user=Depends(require_role("admin", "trainer")),  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    from app.services.project_service import archive_project as archive_project_svc

    settings = request.app.state.settings
    try:
        res = await archive_project_svc(settings, owner_id=int(user.id), project_id=int(project_id))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e

    from app.services.audit_log_service import create_audit_log

    background_tasks.add_task(
        create_audit_log,
        settings,
        user_id=int(user.id),
        action_type="project.archive",
        details={"project_id": int(res.project_id)},
    )
    return res.__dict__
