from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from typing import Any

from celery import Task
from celery.exceptions import Retry

from app.config import get_settings
from app.core.device import GpuLockManager
from app.core.swanlab_tracker import SwanLabTracker
from app.models import Experiment, ExportRecord
from app.models.base import Base
from app.models.db import create_engine, create_session_maker
from app.plugins import PluginRegistry
from app.tasks.celery_app import celery_app


def _cancel_key(experiment_id: int) -> str:
    return f"training:{experiment_id}:cancel"


def _get_redis_sync(redis_url: str):  # type: ignore[no-untyped-def]
    import redis

    return redis.from_url(redis_url)


def _publish(
    redis_url: str,
    channel: str,
    payload: dict[str, Any],
    *,
    history_key: str | None = None,
    max_history: int = 200,
) -> None:
    try:
        r = _get_redis_sync(redis_url)
        msg = json.dumps(payload, ensure_ascii=False)
        r.publish(channel, msg)
        if history_key is not None:
            r.rpush(history_key, msg)
            r.ltrim(history_key, -int(max_history), -1)
        r.close()
    except Exception:
        # Pub/sub is best-effort; streaming is implemented in PH09-01.
        return


async def _update_experiment_status(database_url: str, experiment_id: int, status: str) -> None:
    engine = create_engine(database_url)
    session_maker = create_session_maker(engine)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with session_maker() as session:
        exp = await session.get(Experiment, experiment_id)
        if exp is None:
            raise ValueError(f"Experiment {experiment_id} not found")
        exp.status = status
        exp.updated_at = datetime.now(timezone.utc)
        await session.commit()

    await engine.dispose()


async def _create_export_record(
    database_url: str,
    *,
    export_record_id: int | None = None,
    experiment_id: int,
    format: str,
    file_path: str,
    export_params: dict[str, Any] | None = None,
) -> int:
    engine = create_engine(database_url)
    session_maker = create_session_maker(engine)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    file_size = 0
    try:
        file_size = os.path.getsize(file_path)
    except Exception:
        pass

    export_id: int
    async with session_maker() as session:
        record = None
        if export_record_id is not None:
            record = await session.get(ExportRecord, export_record_id)

        if record is None:
            record = ExportRecord(
                experiment_id=experiment_id,
                format=format,
                file_path=file_path,
                file_size=file_size,
                export_params_json=export_params or {},
            )
            session.add(record)
        else:
            record.experiment_id = experiment_id
            record.format = format
            record.file_path = file_path
            record.file_size = file_size
            record.export_params_json = export_params or {}

        await session.commit()
        export_id = int(record.id)

    await engine.dispose()
    return export_id


async def _acquire_gpu_lock(redis_url: str, device: str, token: str) -> tuple[GpuLockManager, bool]:
    import redis.asyncio as redis_async

    client = redis_async.from_url(redis_url)
    lm = GpuLockManager(client)
    res = await lm.acquire_gpu(device, job_id=token, wait=False)
    return lm, res.acquired


async def _release_gpu_lock(lock_manager: GpuLockManager, device: str, token: str) -> None:
    await lock_manager.release_gpu(device, token=token)


@celery_app.task(bind=True, name="train_task")
def train_task(
    self: Task,
    *,
    experiment_id: int,
    model: str,
    data: str,
    task: str,
    device: str = "cpu",
    params: dict[str, Any] | None = None,
    swanlab: dict[str, Any] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    settings = get_settings()
    db_url = settings.database_url
    redis_url = settings.redis_url
    task_id = str(getattr(self.request, "id", "")) or model

    asyncio.run(_update_experiment_status(db_url, experiment_id, "running"))
    log_channel = f"training:{task_id}:logs"
    metric_channel = f"training:{task_id}:metrics"
    log_history_key = f"{log_channel}:history"

    _publish(redis_url, log_channel, {"event": "started", "task_id": task_id, "experiment_id": experiment_id}, history_key=log_history_key)

    r = None
    lock_manager = None
    try:
        r = _get_redis_sync(redis_url)
        cancel_key = _cancel_key(experiment_id)
        cancel_check = lambda: bool(r.get(cancel_key))  # noqa: E731

        if device.startswith("cuda"):
            lock_manager, acquired = asyncio.run(_acquire_gpu_lock(redis_url, device, task_id))
            if not acquired:
                asyncio.run(_update_experiment_status(db_url, experiment_id, "queued"))
                _publish(
                    redis_url,
                    log_channel,
                    {"event": "queued", "task_id": task_id, "experiment_id": experiment_id},
                    history_key=log_history_key,
                )
                raise self.retry(countdown=5, max_retries=60)

        tracker = None
        class _MetricsPublisher:
            def __init__(self, base_tracker):  # type: ignore[no-untyped-def]
                self._base = base_tracker

            def log_metrics(self, metrics: dict[str, Any], *, step: int | None = None) -> None:
                if self._base is not None:
                    self._base.log_metrics(metrics, step=step)
                _publish(
                    redis_url,
                    metric_channel,
                    {"event": "metrics", "task_id": task_id, "step": step, "metrics": metrics},
                    history_key=f"{metric_channel}:history",
                )

            def finish(self) -> None:
                if self._base is not None:
                    self._base.finish()

        if swanlab and swanlab.get("mode") and swanlab.get("mode") != "disabled":
            base = SwanLabTracker(
                project=str(swanlab.get("project") or "vision-hub"),
                experiment_name=str(swanlab.get("experiment_name") or f"exp-{experiment_id}"),
                config=dict(swanlab.get("config") or {}),
                mode=str(swanlab.get("mode")),
            )
            tracker = _MetricsPublisher(base)
        else:
            tracker = _MetricsPublisher(None)

        checkpoint_path = None
        if resume:
            run_dir = (params or {}).get("project", "runs")
            run_name = (params or {}).get("name", f"exp_{experiment_id}")
            checkpoint_path = os.path.join(str(run_dir), str(run_name), "weights", "last.pt")
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        plugin = PluginRegistry().get_by_model(model)
        result = plugin.train(
            model=model,
            data=data,
            task=task,
            device=device,
            params=params or {},
            tracker=tracker,
            resume=resume,
            checkpoint_path=checkpoint_path,
            cancel_check=cancel_check,
        )

        if cancel_check():
            asyncio.run(_update_experiment_status(db_url, experiment_id, "cancelled"))
            _publish(redis_url, log_channel, {"event": "cancelled", "task_id": task_id, "experiment_id": experiment_id}, history_key=log_history_key)
            return {"task_id": task_id, "status": "cancelled", "result": result}

        asyncio.run(_update_experiment_status(db_url, experiment_id, "completed"))
        _publish(redis_url, log_channel, {"event": "completed", "task_id": task_id, "experiment_id": experiment_id}, history_key=log_history_key)
        return {"task_id": task_id, "status": "completed", "result": result}
    except Retry:
        raise
    except Exception as e:
        asyncio.run(_update_experiment_status(db_url, experiment_id, "failed"))
        _publish(redis_url, log_channel, {"event": "failed", "task_id": task_id, "experiment_id": experiment_id, "error": str(e)}, history_key=log_history_key)
        raise
    finally:
        if r is not None:
            try:
                r.close()
            except Exception:
                pass
        if lock_manager is not None and device.startswith("cuda"):
            try:
                asyncio.run(_release_gpu_lock(lock_manager, device, task_id))
            except Exception:
                pass
            redis_client = getattr(lock_manager, "_redis", None)
            close = getattr(redis_client, "close", None)
            if close is not None:
                try:
                    asyncio.run(close())
                except Exception:
                    pass


@celery_app.task(bind=True, name="cancel_train_task")
def cancel_train_task(
    self: Task,
    *,
    experiment_id: int,
    ttl_s: int = 60 * 60,
) -> dict[str, Any]:
    settings = get_settings()
    db_url = settings.database_url
    redis_url = settings.redis_url

    r = _get_redis_sync(redis_url)
    r.set(_cancel_key(experiment_id), "1", ex=int(ttl_s))
    r.close()

    asyncio.run(_update_experiment_status(db_url, experiment_id, "cancelling"))
    _publish(redis_url, f"training:{experiment_id}:logs", {"event": "cancel_requested", "experiment_id": experiment_id})
    return {"experiment_id": experiment_id, "status": "cancelling"}


@celery_app.task(bind=True, name="export_task")
def export_task(
    self: Task,
    *,
    experiment_id: int,
    export_record_id: int | None = None,
    model: str,
    format: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    db_url = settings.database_url
    redis_url = settings.redis_url
    task_id = str(getattr(self.request, "id", "")) or model

    try:
        plugin = PluginRegistry().get_by_model(model)
        path = plugin.export(model=model, format=format, params=params or {})
        export_id = asyncio.run(
            _create_export_record(
                db_url,
                export_record_id=export_record_id,
                experiment_id=experiment_id,
                format=format,
                file_path=path,
                export_params={**(params or {}), "celery_task_id": task_id, "status": "completed"},
            )
        )

        _publish(redis_url, f"export:{experiment_id}:logs", {"event": "completed", "task_id": task_id, "path": path})
        return {"task_id": task_id, "status": "completed", "job_id": export_id, "path": path}
    except Exception as e:
        if export_record_id is not None:
            try:
                asyncio.run(
                    _create_export_record(
                        db_url,
                        export_record_id=export_record_id,
                        experiment_id=experiment_id,
                        format=format,
                        file_path="",
                        export_params={**(params or {}), "celery_task_id": task_id, "status": "failed", "error": str(e)},
                    )
                )
            except Exception:
                pass

        _publish(redis_url, f"export:{experiment_id}:logs", {"event": "failed", "task_id": task_id, "error": str(e)})
        raise
