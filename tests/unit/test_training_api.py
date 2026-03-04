from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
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
    db_path = tmp_path / "api.db"
    settings = Settings(
        _env_file=(),
        database_url=f"sqlite+aiosqlite:///{db_path}",
        redis_url="redis://localhost:6379/0",
        bcrypt_rounds=4,
    )
    app = main.create_app(settings=settings)
    return TestClient(app)


def test_create_job_invalid_model_returns_422(tmp_path) -> None:
    registry = PluginRegistry()
    registry.clear()

    client = _make_app(tmp_path)
    settings = client.app.state.settings
    user = asyncio.run(
        register_user(settings, username="trainer", email="t@example.com", password="pw123456", role="trainer")
    )
    access, _refresh = create_token_pair(settings, user_id=user.id)
    with client:
        res = client.post(
            "/api/v1/training/jobs",
            json={"model": "unknown", "task": "detect", "dataset": str(tmp_path), "device": "cpu"},
            headers={"Authorization": f"Bearer {access}"},
        )
        assert res.status_code == 422
        assert res.json()["error"]["code"] == "HTTP_422"


def test_create_list_cancel_resume_flow(tmp_path, monkeypatch) -> None:
    registry = PluginRegistry()
    registry.clear()
    registry.register(_DummyPlugin())

    dataset_file = tmp_path / "data.yaml"
    dataset_file.write_text("path: .\ntrain: images\nval: images\n", encoding="utf-8")

    # Patch celery enqueue to avoid broker dependency.
    import app.tasks.training_tasks as tasks_mod

    monkeypatch.setattr(tasks_mod.train_task, "delay", lambda **kwargs: _DummyAsyncResult("task-123"))
    monkeypatch.setattr(tasks_mod.cancel_train_task, "delay", lambda **kwargs: _DummyAsyncResult("cancel-1"))

    client = _make_app(tmp_path)
    settings = client.app.state.settings
    user = asyncio.run(
        register_user(settings, username="trainer", email="t@example.com", password="pw123456", role="trainer")
    )
    access, _refresh = create_token_pair(settings, user_id=user.id)
    headers = {"Authorization": f"Bearer {access}"}
    with client:
        res = client.post(
            "/api/v1/training/jobs",
            json={
                "model": "dummy",
                "task": "detect",
                "dataset": str(dataset_file),
                "device": "cpu",
                "params": {},
                "swanlab": {"mode": "disabled"},
            },
            headers=headers,
        )
        assert res.status_code == 202
        body = res.json()
        assert body["task_id"] == "task-123"
        job_id = body["job_id"]

        res_list = client.get("/api/v1/training/jobs", headers=headers)
        assert res_list.status_code == 200
        assert res_list.json()["total"] >= 1

        res_get = client.get(f"/api/v1/training/jobs/{job_id}", headers=headers)
        assert res_get.status_code == 200
        assert res_get.json()["job_id"] == job_id

        res_cancel = client.post(f"/api/v1/training/jobs/{job_id}/cancel", headers=headers)
        assert res_cancel.status_code == 202
        assert res_cancel.json()["status"] == "cancelling"

        # Resume uses train_task.delay again (patched above).
        res_resume = client.post(f"/api/v1/training/jobs/{job_id}/resume", headers=headers)
        assert res_resume.status_code == 202
        assert res_resume.json()["task_id"] == "task-123"
