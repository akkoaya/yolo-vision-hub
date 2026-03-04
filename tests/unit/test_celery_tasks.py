from __future__ import annotations

import asyncio
from pathlib import Path

from app.config import get_settings
from app.models import Experiment, Project, User
from app.models.base import Base
from app.models.db import create_engine, create_session_maker
from app.plugins import BaseTrainerPlugin, PluginRegistry
from app.tasks.celery_app import celery_app
import app.tasks.training_tasks as tasks_mod


class _FakeRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}

    def get(self, key: str):  # type: ignore[no-untyped-def]
        v = self.kv.get(key)
        return v.encode("utf-8") if v is not None else None

    def set(self, key: str, value: str, ex: int | None = None):  # type: ignore[no-untyped-def]
        self.kv[key] = value
        return True

    def publish(self, channel: str, message: str):  # type: ignore[no-untyped-def]
        return 1

    def close(self) -> None:
        return None


def _setup_sqlite_db(db_path: Path) -> int:
    async def _run() -> int:
        engine = create_engine(f"sqlite+aiosqlite:///{db_path}")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        session_maker = create_session_maker(engine)
        async with session_maker() as session:
            user = User(username="u1", email="u1@example.com", hashed_password="x", role="admin")
            session.add(user)
            await session.flush()

            project = Project(name="p1", owner_id=user.id, status="active")
            session.add(project)
            await session.flush()

            exp = Experiment(project_id=project.id, model_name="dummy", task_type="detect", status="queued")
            session.add(exp)
            await session.flush()
            exp_id = exp.id
            await session.commit()

        await engine.dispose()
        return exp_id

    return asyncio.run(_run())


def _get_experiment_status(db_path: Path, exp_id: int) -> str:
    async def _run() -> str:
        engine = create_engine(f"sqlite+aiosqlite:///{db_path}")
        session_maker = create_session_maker(engine)
        async with session_maker() as session:
            exp = await session.get(Experiment, exp_id)
            assert exp is not None
            status = exp.status
        await engine.dispose()
        return status

    return asyncio.run(_run())


def test_train_task_updates_db_status_and_releases_lock(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "test.db"
    exp_id = _setup_sqlite_db(db_path)

    # Ensure fresh settings for this test.
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    get_settings.cache_clear()

    # Celery in eager mode for unit tests.
    celery_app.conf.task_always_eager = True
    celery_app.conf.task_eager_propagates = True

    # No-op pubsub.
    monkeypatch.setattr(tasks_mod, "_publish", lambda *args, **kwargs: None)
    monkeypatch.setattr(tasks_mod, "_get_redis_sync", lambda *args, **kwargs: _FakeRedis())

    released = {"ok": False}

    async def _fake_acquire(redis_url: str, device: str, token: str):  # type: ignore[no-untyped-def]
        class _LM:
            async def release_gpu(self, device_id: str, *, token: str):  # type: ignore[no-untyped-def]
                released["ok"] = True
                return True

        return _LM(), True

    async def _fake_release(lock_manager, device: str, token: str):  # type: ignore[no-untyped-def]
        await lock_manager.release_gpu(device, token=token)

    monkeypatch.setattr(tasks_mod, "_acquire_gpu_lock", _fake_acquire)
    monkeypatch.setattr(tasks_mod, "_release_gpu_lock", _fake_release)

    registry = PluginRegistry()
    registry.clear()

    class _DummyPlugin(BaseTrainerPlugin):
        def get_supported_models(self) -> list[str]:
            return ["dummy"]

        def get_supported_tasks(self) -> list[str]:
            return ["detect"]

        def get_train_params_schema(self) -> dict:
            return {}

        def train(self, **kwargs):  # type: ignore[no-untyped-def]
            # Status should already be set to running before training starts.
            assert _get_experiment_status(db_path, exp_id) == "running"
            return {"trained": True}

        def get_export_formats(self) -> list[str]:
            return ["onnx"]

        def export(self, **kwargs):  # type: ignore[no-untyped-def]
            return "out.onnx"

        def predict(self, **kwargs):  # type: ignore[no-untyped-def]
            return []

    registry.register(_DummyPlugin())

    res = tasks_mod.train_task.delay(
        experiment_id=exp_id,
        model="dummy",
        data="data.yaml",
        task="detect",
        device="cuda:0",
        params={},
        swanlab={"mode": "disabled"},
    )
    assert res.get()["status"] == "completed"
    assert _get_experiment_status(db_path, exp_id) == "completed"
    assert released["ok"] is True


def test_export_task_creates_export_record(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "test.db"
    exp_id = _setup_sqlite_db(db_path)

    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    get_settings.cache_clear()

    celery_app.conf.task_always_eager = True
    celery_app.conf.task_eager_propagates = True

    monkeypatch.setattr(tasks_mod, "_publish", lambda *args, **kwargs: None)
    monkeypatch.setattr(tasks_mod, "_get_redis_sync", lambda *args, **kwargs: _FakeRedis())

    export_file = tmp_path / "model.onnx"
    export_file.write_bytes(b"x" * 10)

    registry = PluginRegistry()
    registry.clear()

    class _DummyPlugin(BaseTrainerPlugin):
        def get_supported_models(self) -> list[str]:
            return ["dummy"]

        def get_supported_tasks(self) -> list[str]:
            return ["detect"]

        def get_train_params_schema(self) -> dict:
            return {}

        def train(self, **kwargs):  # type: ignore[no-untyped-def]
            return None

        def get_export_formats(self) -> list[str]:
            return ["onnx"]

        def export(self, **kwargs):  # type: ignore[no-untyped-def]
            return str(export_file)

        def predict(self, **kwargs):  # type: ignore[no-untyped-def]
            return []

    registry.register(_DummyPlugin())

    res = tasks_mod.export_task.delay(experiment_id=exp_id, model="dummy", format="onnx", params={})
    assert res.get()["path"].endswith(".onnx")

    # Simple check: query back via session.
    async def _has_record() -> bool:
        from sqlalchemy import select

        engine = create_engine(f"sqlite+aiosqlite:///{db_path}")
        session_maker = create_session_maker(engine)
        async with session_maker() as session:
            rows = (await session.execute(select(tasks_mod.ExportRecord))).scalars().all()  # type: ignore[attr-defined]
        await engine.dispose()
        return len(rows) == 1

    assert asyncio.run(_has_record()) is True
