from __future__ import annotations

import asyncio
from types import SimpleNamespace

from app.config import Settings
from app.ui.gradio_i18n import zh
from app.ui.pages.export import (
    get_download_file,
    get_export_history,
    list_experiment_choices,
    resolve_export_formats,
    submit_export,
)


def test_list_experiment_choices_formats_labels(monkeypatch) -> None:
    async def _fake_list_jobs(settings, *, page, page_size):  # type: ignore[no-untyped-def]
        return {"items": [{"job_id": 1, "model": "yolo", "status": "completed"}]}

    import app.services.training_service as training_mod

    monkeypatch.setattr(training_mod, "list_jobs", _fake_list_jobs)

    settings = Settings(_env_file=())
    choices = asyncio.run(list_experiment_choices(settings, limit=10))
    assert choices == [(f"#1 yolo ({zh('completed')})", 1)]


def test_resolve_export_formats_filters_plugin_formats(monkeypatch) -> None:
    async def _fake_get_job(settings, job_id):  # type: ignore[no-untyped-def]
        return {"job_id": job_id, "model": "dummy-model"}

    class _DummyPlugin:
        def get_export_formats(self) -> list[str]:
            return ["ONNX", "torchscript", "onnx", ""]

    import app.services.training_service as training_mod
    import app.ui.pages.export as export_page

    monkeypatch.setattr(training_mod, "get_job", _fake_get_job)
    monkeypatch.setattr(export_page.PluginRegistry, "get_by_model", lambda self, model: _DummyPlugin())

    settings = Settings(_env_file=())
    model, fmts = asyncio.run(resolve_export_formats(settings, experiment_id=1))
    assert model == "dummy-model"
    assert fmts == ["onnx", "torchscript"]


def test_submit_export_calls_backend(monkeypatch) -> None:
    called: dict[str, object] = {}

    async def _fake_create_export_job(settings, **kwargs):  # type: ignore[no-untyped-def]
        called["settings"] = settings
        called["kwargs"] = kwargs
        return SimpleNamespace(job_id=10, task_id="task-1", status="queued")

    import app.services.export_service as export_mod

    monkeypatch.setattr(export_mod, "create_export_job", _fake_create_export_job)

    settings = Settings(_env_file=())
    res = asyncio.run(
        submit_export(
            settings,
            experiment_id=2,
            format="onnx",
            imgsz=640,
            batch=4,
            half=True,
            dynamic=False,
        )
    )

    assert res["job_id"] == 10
    assert res["status"] == "queued"
    assert called["settings"] is settings
    assert called["kwargs"]["experiment_id"] == 2
    assert called["kwargs"]["format"] == "onnx"
    assert called["kwargs"]["params"]["imgsz"] == 640
    assert called["kwargs"]["params"]["batch"] == 4
    assert called["kwargs"]["params"]["half"] is True


def test_submit_export_returns_error_on_value_error(monkeypatch) -> None:
    async def _fake_create_export_job(settings, **kwargs):  # type: ignore[no-untyped-def]
        raise ValueError("bad")

    import app.services.export_service as export_mod

    monkeypatch.setattr(export_mod, "create_export_job", _fake_create_export_job)

    settings = Settings(_env_file=())
    res = asyncio.run(
        submit_export(
            settings,
            experiment_id=2,
            format="onnx",
            imgsz=None,
            batch=None,
            half=False,
            dynamic=False,
        )
    )
    assert res["error"] == "bad"


def test_get_export_history_shapes_rows(monkeypatch) -> None:
    async def _fake_list_exports(settings, **kwargs):  # type: ignore[no-untyped-def]
        return {
            "items": [
                {"job_id": 1, "format": "onnx", "status": "completed", "file_size": 123, "created_at": "now"},
                {"job_id": 2, "format": "tflite", "status": "failed", "file_size": 0, "created_at": None},
            ]
        }

    import app.services.export_service as export_mod

    monkeypatch.setattr(export_mod, "list_exports", _fake_list_exports)

    settings = Settings(_env_file=())
    rows = asyncio.run(get_export_history(settings, experiment_id=1))
    assert rows[0][0] == 1
    assert rows[0][1] == "onnx"
    assert rows[1][2] == "failed"


def test_get_download_file_returns_none_on_error(monkeypatch) -> None:
    async def _fake_get_download_path(settings, **kwargs):  # type: ignore[no-untyped-def]
        raise ValueError("missing")

    import app.services.export_service as export_mod

    monkeypatch.setattr(export_mod, "get_download_path", _fake_get_download_path)

    settings = Settings(_env_file=())
    assert asyncio.run(get_download_file(settings, job_id=1)) is None
