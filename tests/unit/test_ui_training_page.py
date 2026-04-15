from __future__ import annotations

import asyncio
from types import SimpleNamespace

import gradio as gr

from app.config import Settings
from app.ui.pages.training import (
    build_training_page,
    infer_widget_kind,
    load_training_form_state,
    stash_training_form_state,
    submit_training_job,
    swanlab_api_key_visible,
    validate_swanlab_api_key,
)


def test_infer_widget_kind_maps_schema_types() -> None:
    assert infer_widget_kind({"type": "integer", "minimum": 1, "maximum": 10}) == "slider"
    assert infer_widget_kind({"type": "integer", "minimum": 1}) == "number"
    assert infer_widget_kind({"type": "number", "minimum": 0}) == "number"
    assert infer_widget_kind({"type": "boolean"}) == "checkbox"
    assert infer_widget_kind({"type": "string", "enum": ["a", "b"]}) == "dropdown"
    assert infer_widget_kind({"type": "string"}) == "textbox"


def test_swanlab_api_key_visible_only_for_cloud() -> None:
    assert swanlab_api_key_visible("cloud") is True
    assert swanlab_api_key_visible("local") is False
    assert swanlab_api_key_visible("disabled") is False


def test_validate_swanlab_api_key_requires_key_for_cloud() -> None:
    assert validate_swanlab_api_key("disabled", "") is None
    assert validate_swanlab_api_key("local", "") is None
    assert validate_swanlab_api_key("cloud", "") is not None
    assert validate_swanlab_api_key("cloud", "sk-test") is None


def test_training_form_state_cached_per_model() -> None:
    cache: dict[str, object] = {}
    cache = stash_training_form_state(
        cache,
        model="model-a",
        task="detect",
        field_names=["epochs", "lr0"],
        field_values=(10, 0.02),
    )
    cache = stash_training_form_state(
        cache,
        model="model-b",
        task="segment",
        field_names=["epochs", "lr0"],
        field_values=(20, 0.03),
    )

    task_a, hp_a = load_training_form_state(cache, model="model-a")
    assert task_a == "detect"
    assert hp_a["epochs"] == 10
    assert hp_a["lr0"] == 0.02

    task_b, hp_b = load_training_form_state(cache, model="model-b")
    assert task_b == "segment"
    assert hp_b["epochs"] == 20
    assert hp_b["lr0"] == 0.03


def test_submit_training_job_calls_backend_when_valid(monkeypatch) -> None:
    called: dict[str, object] = {}

    async def _fake_create_training_job(settings, **kwargs):  # type: ignore[no-untyped-def]
        called["settings"] = settings
        called["kwargs"] = kwargs
        return SimpleNamespace(job_id="job-1", task_id="task-1", status="queued")

    import app.services.training_service as service_mod

    monkeypatch.setattr(service_mod, "create_training_job", _fake_create_training_job)

    settings = Settings(_env_file=())
    res = asyncio.run(
        submit_training_job(
            settings=settings,
            model="dummy-model",
            task="detect",
            dataset="data.yaml",
            device="cpu",
            params={"epochs": 1},
            swanlab_mode="disabled",
            swanlab_api_key="",
            swanlab_project="vision-hub",
            swanlab_experiment_name="exp-1",
        )
    )

    assert res["job_id"] == "job-1"
    assert res["task_id"] == "task-1"
    assert called["settings"] is settings
    assert isinstance(called["kwargs"], dict)
    assert called["kwargs"]["model"] == "dummy-model"


def test_submit_training_job_rejects_cloud_without_api_key(monkeypatch) -> None:
    async def _fake_create_training_job(settings, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("create_training_job must not be called for invalid inputs")

    import app.services.training_service as service_mod

    monkeypatch.setattr(service_mod, "create_training_job", _fake_create_training_job)

    settings = Settings(_env_file=())
    res = asyncio.run(
        submit_training_job(
            settings=settings,
            model="dummy-model",
            task="detect",
            dataset="data.yaml",
            device="cpu",
            params={},
            swanlab_mode="cloud",
            swanlab_api_key="",
            swanlab_project="vision-hub",
            swanlab_experiment_name="exp-1",
        )
    )
    assert "error" in res


def test_submit_training_job_returns_backend_validation_error(monkeypatch) -> None:
    async def _fake_create_training_job(settings, **kwargs):  # type: ignore[no-untyped-def]
        raise ValueError("Dataset path must point to data.yaml")

    import app.services.training_service as service_mod

    monkeypatch.setattr(service_mod, "create_training_job", _fake_create_training_job)

    settings = Settings(_env_file=())
    res = asyncio.run(
        submit_training_job(
            settings=settings,
            model="dummy-model",
            task="detect",
            dataset="runs/FASDD_CV/images",
            device="cpu",
            params={},
            swanlab_mode="disabled",
            swanlab_api_key="",
            swanlab_project="vision-hub",
            swanlab_experiment_name="exp-1",
        )
    )

    assert res == {"error": "Dataset path must point to data.yaml"}


def test_training_page_task_dropdown_uses_localized_choices() -> None:
    with gr.Blocks() as demo:
        build_training_page()

    task_dropdown = next(
        comp for comp in demo.config["components"] if comp.get("type") == "dropdown" and comp["props"].get("value") == "detect"
    )
    assert [list(choice) for choice in task_dropdown["props"]["choices"]] == [["检测", "detect"]]
