from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select

from app.config import Settings
from app.models import Experiment, Project
from app.models.base import Base
from app.models.db import create_engine, create_session_maker


@dataclass(frozen=True)
class ProjectPayload:
    project_id: int
    name: str
    description: str | None
    status: str
    owner_id: int
    created_at: str | None
    updated_at: str | None


async def _ensure_schema(settings: Settings) -> None:
    engine = create_engine(settings.database_url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await engine.dispose()


def _project_to_payload(p: Project) -> ProjectPayload:
    return ProjectPayload(
        project_id=int(p.id),
        name=str(p.name),
        description=str(p.description) if p.description is not None else None,
        status=str(p.status),
        owner_id=int(p.owner_id),
        created_at=p.created_at.isoformat() if p.created_at else None,
        updated_at=p.updated_at.isoformat() if p.updated_at else None,
    )


async def create_project(
    settings: Settings,
    *,
    owner_id: int,
    name: str,
    description: str | None = None,
) -> ProjectPayload:
    name = str(name).strip()
    if not name:
        raise ValueError("Project name is required")

    await _ensure_schema(settings)
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        project = Project(
            name=name,
            description=str(description).strip() if description is not None else None,
            owner_id=int(owner_id),
            status="active",
        )
        session.add(project)
        await session.commit()
        await session.refresh(project)
        payload = _project_to_payload(project)
    await engine.dispose()
    return payload


async def get_project(settings: Settings, *, owner_id: int, project_id: int) -> ProjectPayload:
    await _ensure_schema(settings)
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        project = await session.get(Project, int(project_id))
        if project is None or int(project.owner_id) != int(owner_id):
            raise ValueError(f"Project {project_id} not found")
        payload = _project_to_payload(project)
    await engine.dispose()
    return payload


async def archive_project(settings: Settings, *, owner_id: int, project_id: int) -> ProjectPayload:
    await _ensure_schema(settings)
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        project = await session.get(Project, int(project_id))
        if project is None or int(project.owner_id) != int(owner_id):
            raise ValueError(f"Project {project_id} not found")
        project.status = "archived"
        await session.commit()
        await session.refresh(project)
        payload = _project_to_payload(project)
    await engine.dispose()
    return payload


async def list_projects(
    settings: Settings,
    *,
    owner_id: int,
    include_archived: bool = False,
    page: int = 1,
    page_size: int = 20,
) -> dict[str, Any]:
    await _ensure_schema(settings)
    page = max(1, int(page))
    page_size = max(1, min(100, int(page_size)))
    offset = (page - 1) * page_size

    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        total_q = select(func.count(Project.id)).where(Project.owner_id == int(owner_id))
        q = select(Project).where(Project.owner_id == int(owner_id))
        if not include_archived:
            total_q = total_q.where(Project.status != "archived")
            q = q.where(Project.status != "archived")
        total = await session.scalar(total_q)
        rows = (
            await session.execute(q.order_by(Project.updated_at.desc()).offset(offset).limit(page_size))
        ).scalars().all()
        items = [_project_to_payload(p).__dict__ for p in rows]
    await engine.dispose()
    return {"items": items, "page": page, "page_size": page_size, "total": int(total or 0)}


async def list_experiments(
    settings: Settings,
    *,
    owner_id: int,
    project_id: int | None = None,
    status: str | None = None,
    model: str | None = None,
    task: str | None = None,
    sort_by: str | None = None,
    sort_order: str = "desc",
    page: int = 1,
    page_size: int = 50,
) -> dict[str, Any]:
    await _ensure_schema(settings)
    page = max(1, int(page))
    page_size = max(1, min(200, int(page_size)))
    offset = (page - 1) * page_size

    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        q = select(Experiment).join(Project).where(Project.owner_id == int(owner_id))
        if project_id is not None:
            q = q.where(Experiment.project_id == int(project_id))
        if status:
            q = q.where(Experiment.status == str(status))
        if model:
            q = q.where(Experiment.model_name == str(model))
        if task:
            q = q.where(Experiment.task_type == str(task))

        rows = (await session.execute(q.order_by(Experiment.created_at.desc()))).scalars().all()

        items: list[dict[str, Any]] = []
        for e in rows:
            items.append(
                {
                    "experiment_id": int(e.id),
                    "project_id": int(e.project_id),
                    "model": str(e.model_name),
                    "task": str(e.task_type),
                    "status": str(e.status),
                    "metrics": dict(e.metrics_json or {}),
                    "created_at": e.created_at.isoformat() if e.created_at else None,
                    "updated_at": e.updated_at.isoformat() if e.updated_at else None,
                }
            )

    await engine.dispose()

    reverse = str(sort_order).lower() != "asc"
    sort_by = (sort_by or "").strip()
    if sort_by:
        if sort_by.startswith("metric:"):
            key = sort_by[len("metric:") :].strip()

            def _k(it: dict[str, Any]):  # type: ignore[no-untyped-def]
                v = (it.get("metrics") or {}).get(key)
                try:
                    return float(v)
                except Exception:
                    return float("-inf") if reverse else float("inf")

        else:

            def _k(it: dict[str, Any]):  # type: ignore[no-untyped-def]
                return it.get(sort_by)

        items = sorted(items, key=_k, reverse=reverse)

    total = len(items)
    items = items[offset : offset + page_size]
    return {"items": items, "page": page, "page_size": page_size, "total": total}


async def get_experiments_by_ids(
    settings: Settings,
    *,
    owner_id: int,
    experiment_ids: list[int],
) -> list[dict[str, Any]]:
    await _ensure_schema(settings)

    ids = [int(x) for x in experiment_ids if int(x) > 0]
    if not ids:
        return []

    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        q = (
            select(Experiment)
            .join(Project)
            .where(Project.owner_id == int(owner_id), Experiment.id.in_(ids))
            .order_by(Experiment.id.asc())
        )
        rows = (await session.execute(q)).scalars().all()

        items: list[dict[str, Any]] = []
        for e in rows:
            cfg = dict(e.config_json or {})
            items.append(
                {
                    "experiment_id": int(e.id),
                    "project_id": int(e.project_id),
                    "model": str(e.model_name),
                    "task": str(e.task_type),
                    "status": str(e.status),
                    "config": cfg,
                    "metrics": dict(e.metrics_json or {}),
                    "created_at": e.created_at.isoformat() if e.created_at else None,
                    "updated_at": e.updated_at.isoformat() if e.updated_at else None,
                    "celery_task_id": str(cfg.get("celery_task_id") or "").strip() or None,
                }
            )

    await engine.dispose()

    by_id = {int(it["experiment_id"]): it for it in items}
    return [by_id[i] for i in ids if i in by_id]
