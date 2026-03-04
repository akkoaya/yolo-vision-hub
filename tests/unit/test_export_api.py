from __future__ import annotations

import asyncio
import os
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.models import ExportRecord
from app.models.db import create_engine, create_session_maker
from app.plugins import BaseTrainerPlugin, PluginRegistry
from app.services.auth_service import create_token_pair, register_user
import app.main as main


class _DummyAsyncResult:
    def __init__(self, task_id: str) -> None:
        self.id = task_id


class _DummyPlugin(BaseTrainerPlugin):
    def get_supported_models(self) -> list[str]:
        return ["dummy"]

    def get_supported_tasks(self) -> list[str]:
        return ["detect"]

    def get_train_params_schema(self) -> dict:
        return {}

    def train(self, **kwargs):  # type: ignore[no-untyped-def]
        return {"ok": True}

    def get_export_formats(self) -> list[str]:
        return ["onnx"]

    def export(self, **kwargs):  # type: ignore[no-untyped-def]
        return "out.onnx"

    def predict(self, **kwargs):  # type: ignore[no-untyped-def]
        return []


def _make_app(tmp_path: Path) -> TestClient:
    db_path = tmp_path / "export.db"
    settings = Settings(
        _env_file=(),
        database_url=f"sqlite+aiosqlite:///{db_path}",
        redis_url="redis://localhost:6379/0",
        bcrypt_rounds=4,
    )
    app = main.create_app(settings=settings)
    return TestClient(app)


async def _set_export_record_file(settings: Settings, *, export_job_id: int, file_path: str) -> None:
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    file_size = 0
    try:
        file_size = int(os.path.getsize(file_path))
    except Exception:
        file_size = 0
    async with session_maker() as session:
        record = await session.get(ExportRecord, int(export_job_id))
        assert record is not None
        record.file_path = file_path
        record.file_size = file_size
        record.export_params_json = {**dict(record.export_params_json or {}), "status": "completed"}
        await session.commit()
    await engine.dispose()


def test_export_create_job_validates_format_and_download_streams_file(tmp_path, monkeypatch) -> None:
    registry = PluginRegistry()
    registry.clear()
    registry.register(_DummyPlugin())

    # Patch celery enqueue to avoid broker dependency.
    import app.tasks.training_tasks as tasks_mod

    monkeypatch.setattr(tasks_mod.train_task, "delay", lambda **kwargs: _DummyAsyncResult("task-123"))
    monkeypatch.setattr(tasks_mod.export_task, "delay", lambda **kwargs: _DummyAsyncResult("export-1"))

    client = _make_app(tmp_path)
    settings = client.app.state.settings
    user = asyncio.run(
        register_user(settings, username="trainer", email="t@example.com", password="pw123456", role="trainer")
    )
    access, _ = create_token_pair(settings, user_id=user.id)
    headers = {"Authorization": f"Bearer {access}"}

    dataset_file = tmp_path / "data.yaml"
    dataset_file.write_text("path: .\ntrain: images\nval: images\n", encoding="utf-8")

    with client:
        # Create an experiment via training API.
        res_train = client.post(
            "/api/v1/training/jobs",
            json={"model": "dummy", "task": "detect", "dataset": str(dataset_file), "device": "cpu"},
            headers=headers,
        )
        assert res_train.status_code == 202
        experiment_id = int(res_train.json()["job_id"])

        # Unsupported format
        res_bad = client.post(
            "/api/v1/export/jobs",
            json={"experiment_id": experiment_id, "format": "bad", "params": {}},
            headers=headers,
        )
        assert res_bad.status_code == 422

        # Valid format returns queued job id + task id
        res_ok = client.post(
            "/api/v1/export/jobs",
            json={"experiment_id": experiment_id, "format": "onnx", "params": {}},
            headers=headers,
        )
        assert res_ok.status_code == 202
        export_job_id = int(res_ok.json()["job_id"])

        # Populate file path for download.
        out_file = tmp_path / "model.onnx"
        out_file.write_bytes(b"onnx-bytes")
        asyncio.run(_set_export_record_file(settings, export_job_id=export_job_id, file_path=str(out_file)))

        res_dl = client.get(f"/api/v1/export/jobs/{export_job_id}/download", headers=headers)
        assert res_dl.status_code == 200
        assert res_dl.content == b"onnx-bytes"


def test_download_missing_file_returns_404(tmp_path, monkeypatch) -> None:
    registry = PluginRegistry()
    registry.clear()
    registry.register(_DummyPlugin())

    import app.tasks.training_tasks as tasks_mod

    monkeypatch.setattr(tasks_mod.train_task, "delay", lambda **kwargs: _DummyAsyncResult("task-123"))
    monkeypatch.setattr(tasks_mod.export_task, "delay", lambda **kwargs: _DummyAsyncResult("export-1"))

    client = _make_app(tmp_path)
    settings = client.app.state.settings
    user = asyncio.run(
        register_user(settings, username="trainer", email="t@example.com", password="pw123456", role="trainer")
    )
    access, _ = create_token_pair(settings, user_id=user.id)
    headers = {"Authorization": f"Bearer {access}"}

    dataset_file = tmp_path / "data.yaml"
    dataset_file.write_text("path: .\ntrain: images\nval: images\n", encoding="utf-8")

    with client:
        res_train = client.post(
            "/api/v1/training/jobs",
            json={"model": "dummy", "task": "detect", "dataset": str(dataset_file), "device": "cpu"},
            headers=headers,
        )
        experiment_id = int(res_train.json()["job_id"])

        res_ok = client.post(
            "/api/v1/export/jobs",
            json={"experiment_id": experiment_id, "format": "onnx", "params": {}},
            headers=headers,
        )
        export_job_id = int(res_ok.json()["job_id"])

        # Set missing file path.
        missing = tmp_path / "missing.onnx"
        asyncio.run(_set_export_record_file(settings, export_job_id=export_job_id, file_path=str(missing)))

        res_dl = client.get(f"/api/v1/export/jobs/{export_job_id}/download", headers=headers)
        assert res_dl.status_code == 404
