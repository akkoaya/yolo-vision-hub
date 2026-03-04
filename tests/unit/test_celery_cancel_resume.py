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


def _get_status(db_path: Path, exp_id: int) -> str:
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


def test_cancel_task_sets_flag_and_status(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "test.db"
    exp_id = _setup_sqlite_db(db_path)

    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    get_settings.cache_clear()

    celery_app.conf.task_always_eager = True
    celery_app.conf.task_eager_propagates = True

    fake_redis = _FakeRedis()
    monkeypatch.setattr(tasks_mod, "_publish", lambda *args, **kwargs: None)
    monkeypatch.setattr(tasks_mod, "_get_redis_sync", lambda *args, **kwargs: fake_redis)

    res = tasks_mod.cancel_train_task.delay(experiment_id=exp_id, ttl_s=60)
    assert res.get()["status"] == "cancelling"
    assert fake_redis.kv[tasks_mod._cancel_key(exp_id)] == "1"
    assert _get_status(db_path, exp_id) == "cancelling"


def test_train_task_marks_cancelled_when_flag_present(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "test.db"
    exp_id = _setup_sqlite_db(db_path)

    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    get_settings.cache_clear()

    celery_app.conf.task_always_eager = True
    celery_app.conf.task_eager_propagates = True

    fake_redis = _FakeRedis()
    fake_redis.kv[tasks_mod._cancel_key(exp_id)] = "1"
    monkeypatch.setattr(tasks_mod, "_publish", lambda *args, **kwargs: None)
    monkeypatch.setattr(tasks_mod, "_get_redis_sync", lambda *args, **kwargs: fake_redis)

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
            assert kwargs["cancel_check"]() is True
            return {"stopped": True}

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
        device="cpu",
        params={"project": str(tmp_path), "name": f"exp_{exp_id}"},
        swanlab={"mode": "disabled"},
    )
    assert res.get()["status"] == "cancelled"
    assert _get_status(db_path, exp_id) == "cancelled"


def test_train_task_resume_uses_checkpoint_path(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "test.db"
    exp_id = _setup_sqlite_db(db_path)

    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    get_settings.cache_clear()

    celery_app.conf.task_always_eager = True
    celery_app.conf.task_eager_propagates = True

    fake_redis = _FakeRedis()
    monkeypatch.setattr(tasks_mod, "_publish", lambda *args, **kwargs: None)
    monkeypatch.setattr(tasks_mod, "_get_redis_sync", lambda *args, **kwargs: fake_redis)

    run_dir = tmp_path / "runs"
    run_name = f"exp_{exp_id}"
    ckpt = run_dir / run_name / "weights" / "last.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"ckpt")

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
            assert kwargs["resume"] is True
            assert kwargs["checkpoint_path"] == str(ckpt)
            return {"resumed": True}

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
        device="cpu",
        params={"project": str(run_dir), "name": run_name},
        swanlab={"mode": "disabled"},
        resume=True,
    )
    assert res.get()["status"] == "completed"
    assert _get_status(db_path, exp_id) == "completed"

