from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select

from app.config import Settings
from app.core.device import DeviceManager
from app.models import Experiment, Project, User
from app.models.base import Base
from app.models.db import create_engine, create_session_maker
from app.plugins import PluginNotFoundError, PluginRegistry


@dataclass(frozen=True)
class TrainingJob:
    job_id: int
    task_id: str
    status: str


async def _ensure_schema(settings: Settings) -> None:
    engine = create_engine(settings.database_url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await engine.dispose()


async def _ensure_default_project_id(settings: Settings) -> int:
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        user = await session.scalar(select(User).where(User.username == "system"))
        if user is None:
            user = User(
                username="system",
                email="system@example.com",
                hashed_password="!",
                role="admin",
                is_active=False,
                api_keys=[],
            )
            session.add(user)
            await session.flush()

        project = await session.scalar(
            select(Project).where(Project.owner_id == user.id, Project.name == "default")
        )
        if project is None:
            project = Project(name="default", owner_id=user.id, status="active")
            session.add(project)
            await session.flush()

        await session.commit()
        project_id = int(project.id)

    await engine.dispose()
    return project_id


async def create_training_job(
    settings: Settings,
    *,
    model: str,
    task: str,
    dataset: str,
    device: str,
    params: dict[str, Any] | None = None,
    swanlab: dict[str, Any] | None = None,
) -> TrainingJob:
    params = params or {}

    try:
        PluginRegistry().get_by_model(model)
    except PluginNotFoundError as e:
        raise ValueError(str(e)) from e

    DeviceManager().select_device(device)

    if not os.path.exists(dataset):
        raise ValueError(f"Dataset path not found: {dataset}")

    await _ensure_schema(settings)
    project_id = await _ensure_default_project_id(settings)

    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        exp = Experiment(
            project_id=project_id,
            model_name=model,
            task_type=task,
            config_json={"dataset": dataset, "device": device, "params": params, "swanlab": swanlab or {}},
            metrics_json={},
            status="queued",
        )
        session.add(exp)
        await session.flush()
        job_id = int(exp.id)

        train_params = {"project": params.get("project", "runs"), "name": params.get("name", f"exp_{job_id}")}
        merged_params = {**params, **train_params}

        from app.tasks.training_tasks import train_task

        async_result = train_task.delay(
            experiment_id=job_id,
            model=model,
            data=dataset,
            task=task,
            device=device,
            params=merged_params,
            swanlab=swanlab or {"mode": "disabled"},
        )
        task_id = str(async_result.id)
        exp.config_json["celery_task_id"] = task_id
        exp.config_json["params"] = merged_params
        await session.commit()

    await engine.dispose()
    return TrainingJob(job_id=job_id, task_id=task_id, status="queued")


async def get_job(settings: Settings, job_id: int) -> dict[str, Any]:
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        exp = await session.get(Experiment, job_id)
        if exp is None:
            raise ValueError(f"Job {job_id} not found")
        payload = {
            "job_id": int(exp.id),
            "status": exp.status,
            "model": exp.model_name,
            "task": exp.task_type,
            "config": exp.config_json,
            "created_at": exp.created_at.isoformat() if exp.created_at else None,
        }
    await engine.dispose()
    return payload


async def list_jobs(settings: Settings, *, page: int = 1, page_size: int = 20) -> dict[str, Any]:
    page = max(1, int(page))
    page_size = max(1, min(100, int(page_size)))
    offset = (page - 1) * page_size

    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        total = await session.scalar(select(func.count(Experiment.id)))
        rows = (
            await session.execute(
                select(Experiment).order_by(Experiment.created_at.desc()).offset(offset).limit(page_size)
            )
        ).scalars().all()

        items = [
            {
                "job_id": int(e.id),
                "status": e.status,
                "model": e.model_name,
                "task": e.task_type,
                "task_id": (e.config_json or {}).get("celery_task_id"),
            }
            for e in rows
        ]
    await engine.dispose()

    return {"items": items, "page": page, "page_size": page_size, "total": int(total or 0)}


async def cancel_job(settings: Settings, *, job_id: int) -> dict[str, Any]:
    # Idempotent: always enqueue/record cancellation request.
    from app.tasks.training_tasks import cancel_train_task

    cancel_train_task.delay(experiment_id=job_id)
    return {"job_id": job_id, "status": "cancelling"}


async def resume_job(settings: Settings, *, job_id: int) -> dict[str, Any]:
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        exp = await session.get(Experiment, job_id)
        if exp is None:
            raise ValueError(f"Job {job_id} not found")
        cfg = exp.config_json or {}
        dataset = cfg.get("dataset")
        device = cfg.get("device", "cpu")
        params = cfg.get("params", {})
        swanlab = cfg.get("swanlab", {"mode": "disabled"})

        from app.tasks.training_tasks import train_task

        async_result = train_task.delay(
            experiment_id=job_id,
            model=exp.model_name,
            data=str(dataset),
            task=exp.task_type,
            device=str(device),
            params=dict(params),
            swanlab=dict(swanlab),
            resume=True,
        )
        task_id = str(async_result.id)
        exp.config_json["celery_task_id"] = task_id
        await session.commit()

    await engine.dispose()
    return {"job_id": job_id, "task_id": task_id, "status": "queued"}

