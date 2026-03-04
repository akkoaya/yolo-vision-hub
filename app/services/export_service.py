from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select

from app.config import Settings
from app.models import Experiment, ExportRecord
from app.models.base import Base
from app.models.db import create_engine, create_session_maker
from app.plugins import PluginNotFoundError, PluginRegistry


@dataclass(frozen=True)
class ExportJob:
    job_id: int
    task_id: str
    status: str


async def _ensure_schema(settings: Settings) -> None:
    engine = create_engine(settings.database_url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await engine.dispose()


async def create_export_job(
    settings: Settings,
    *,
    experiment_id: int,
    format: str,
    params: dict[str, Any] | None = None,
) -> ExportJob:
    params = params or {}
    format = format.strip().lower()

    await _ensure_schema(settings)

    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        exp = await session.get(Experiment, int(experiment_id))
        if exp is None:
            raise ValueError(f"Experiment {experiment_id} not found")

        try:
            plugin = PluginRegistry().get_by_model(exp.model_name)
        except PluginNotFoundError as e:
            raise ValueError(str(e)) from e

        supported = [f.lower() for f in plugin.get_export_formats()]
        if format not in supported:
            raise ValueError(f"Export format '{format}' is not supported for model '{exp.model_name}'")

        record = ExportRecord(
            experiment_id=int(experiment_id),
            format=format,
            file_path="",
            file_size=0,
            export_params_json={**params, "status": "queued"},
        )
        session.add(record)
        await session.flush()
        job_id = int(record.id)

        from app.tasks.training_tasks import export_task

        async_result = export_task.delay(
            experiment_id=int(experiment_id),
            export_record_id=job_id,
            model=exp.model_name,
            format=format,
            params=params,
        )
        task_id = str(async_result.id)
        record.export_params_json = {**params, "celery_task_id": task_id, "status": "queued"}
        await session.commit()

    await engine.dispose()
    return ExportJob(job_id=job_id, task_id=task_id, status="queued")


async def get_export_status(settings: Settings, *, job_id: int) -> dict[str, Any]:
    await _ensure_schema(settings)
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        record = await session.get(ExportRecord, int(job_id))
        if record is None:
            raise ValueError(f"Export job {job_id} not found")
        meta = dict(record.export_params_json or {})
        payload = {
            "job_id": int(record.id),
            "experiment_id": int(record.experiment_id),
            "format": record.format,
            "status": meta.get("status") or "unknown",
            "task_id": meta.get("celery_task_id"),
            "file_path": record.file_path,
            "file_size": int(record.file_size),
            "created_at": record.created_at.isoformat() if record.created_at else None,
            "export_params": {k: v for k, v in meta.items() if k not in {"status", "celery_task_id"}},
        }
    await engine.dispose()
    return payload


async def list_exports(
    settings: Settings,
    *,
    experiment_id: int | None = None,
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
        total_q = select(func.count(ExportRecord.id))
        if experiment_id is not None:
            total_q = total_q.where(ExportRecord.experiment_id == int(experiment_id))
        total = await session.scalar(total_q)

        q = select(ExportRecord).order_by(ExportRecord.created_at.desc())
        if experiment_id is not None:
            q = q.where(ExportRecord.experiment_id == int(experiment_id))

        rows = (await session.execute(q.offset(offset).limit(page_size))).scalars().all()
        items = []
        for r in rows:
            meta = dict(r.export_params_json or {})
            items.append(
                {
                    "job_id": int(r.id),
                    "experiment_id": int(r.experiment_id),
                    "format": r.format,
                    "status": meta.get("status") or "unknown",
                    "task_id": meta.get("celery_task_id"),
                    "file_size": int(r.file_size),
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
            )
    await engine.dispose()
    return {"items": items, "page": page, "page_size": page_size, "total": int(total or 0)}


async def get_download_path(settings: Settings, *, job_id: int) -> str:
    await _ensure_schema(settings)
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        record = await session.get(ExportRecord, int(job_id))
        if record is None:
            raise ValueError(f"Export job {job_id} not found")
        file_path = str(record.file_path or "").strip()
    await engine.dispose()

    if not file_path or not os.path.exists(file_path):
        raise ValueError("Export file not found")
    return file_path
