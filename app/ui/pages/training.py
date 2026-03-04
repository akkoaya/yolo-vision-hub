from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gradio as gr

from app.config import Settings, get_settings
from app.core.device import DeviceManager
from app.plugins import PluginNotFoundError, PluginRegistry
from app.ui.components.model_selector import render_model_selector


def _device_choices() -> list[str]:
    dm = DeviceManager()
    return [d.id for d in dm.get_available_devices()]


def _get_schema_for_model(model: str) -> dict[str, Any]:
    plugin = PluginRegistry().get_by_model(model)
    return plugin.get_train_params_schema()


@dataclass(frozen=True)
class _Field:
    name: str
    kind: str
    component: gr.Component


def infer_widget_kind(spec: dict[str, Any]) -> str:
    t = spec.get("type")

    if t in {"integer", "number"}:
        if spec.get("minimum") is not None and spec.get("maximum") is not None:
            return "slider"
        return "number"

    if t == "boolean":
        return "checkbox"

    if t == "string" and isinstance(spec.get("enum"), list):
        return "dropdown"

    return "textbox"


def _component_for_schema(name: str, spec: dict[str, Any]) -> _Field:
    t = spec.get("type")
    title = spec.get("title") or name
    default = spec.get("default")
    description = spec.get("description")

    kind = infer_widget_kind(spec)

    if kind == "slider":
        return _Field(
            name=name,
            kind=kind,
            component=gr.Slider(
                label=str(title),
                info=str(description) if description else None,
                minimum=float(spec["minimum"]),
                maximum=float(spec["maximum"]),
                step=1 if t == "integer" else None,
                value=default,
                visible=False,
            ),
        )

    if kind == "number":
        return _Field(
            name=name,
            kind=kind,
            component=gr.Number(
                label=str(title),
                info=str(description) if description else None,
                value=default,
                minimum=spec.get("minimum"),
                maximum=spec.get("maximum"),
                step=1 if t == "integer" else 0.001,
                visible=False,
            ),
        )

    if kind == "checkbox":
        return _Field(
            name=name,
            kind=kind,
            component=gr.Checkbox(
                label=str(title),
                info=str(description) if description else None,
                value=bool(default) if default is not None else False,
                visible=False,
            ),
        )

    if kind == "dropdown":
        return _Field(
            name=name,
            kind=kind,
            component=gr.Dropdown(
                label=str(title),
                info=str(description) if description else None,
                choices=list(spec.get("enum") or []),
                value=default,
                visible=False,
            ),
        )

    return _Field(
        name=name,
        kind=kind,
        component=gr.Textbox(
            label=str(title),
            info=str(description) if description else None,
            value=default,
            visible=False,
        ),
    )


def swanlab_api_key_visible(mode: str) -> bool:
    return mode == "cloud"


def validate_swanlab_api_key(mode: str, api_key: str) -> str | None:
    if mode != "cloud":
        return None
    if api_key.strip():
        return None
    return "SwanLab API key required for cloud mode"


def _build_swanlab_config(
    *,
    mode: str,
    api_key: str,
    project: str,
    experiment_name: str,
) -> dict[str, Any]:
    swanlab: dict[str, Any] = {
        "mode": mode,
        "project": project,
        "experiment_name": experiment_name,
        "config": {},
    }
    if api_key.strip():
        swanlab["api_key"] = api_key.strip()
    return swanlab


def stash_training_form_state(
    cache: dict[str, Any] | None,
    *,
    model: str | None,
    task: str | None,
    field_names: list[str],
    field_values: tuple[Any, ...],
) -> dict[str, Any]:
    updated_cache = dict(cache or {})
    if model:
        updated_cache[model] = {
            "task": task,
            "hyperparams": {k: v for k, v in zip(field_names, field_values)},
        }
    return updated_cache


def load_training_form_state(
    cache: dict[str, Any] | None,
    *,
    model: str,
) -> tuple[str | None, dict[str, Any]]:
    entry = (cache or {}).get(model) or {}
    task = entry.get("task")
    hyperparams = dict(entry.get("hyperparams") or {})
    return task, hyperparams


async def submit_training_job(
    *,
    settings: Settings,
    model: str,
    task: str,
    dataset: str,
    device: str,
    params: dict[str, Any],
    swanlab_mode: str,
    swanlab_api_key: str,
    swanlab_project: str,
    swanlab_experiment_name: str,
) -> dict[str, Any]:
    err = validate_swanlab_api_key(swanlab_mode, swanlab_api_key)
    if err is not None:
        return {"error": err}

    swanlab = _build_swanlab_config(
        mode=swanlab_mode,
        api_key=swanlab_api_key,
        project=swanlab_project,
        experiment_name=swanlab_experiment_name,
    )

    # Filter params to current model schema keys (avoid submitting hidden/unrelated fields).
    try:
        schema = _get_schema_for_model(model)
        allowed = set((schema.get("properties") or {}).keys())
        if allowed:
            params = {k: v for k, v in params.items() if k in allowed}
    except Exception:
        pass

    from app.services.training_service import create_training_job

    job = await create_training_job(
        settings,
        model=model,
        task=task,
        dataset=dataset,
        device=device,
        params=params,
        swanlab=swanlab,
    )
    return {"job_id": job.job_id, "task_id": job.task_id, "status": job.status}


def build_training_page() -> None:
    model = render_model_selector()
    task = gr.Dropdown(label="Task", choices=["detect"], value="detect")
    dataset = gr.Textbox(label="Dataset path", placeholder="Path to dataset yaml/folder")
    device = gr.Dropdown(label="Device", choices=_device_choices(), value="cpu")

    gr.Markdown("## Hyperparameters")
    # Build a union of schema fields across currently-registered plugins (best-effort).
    union_props: dict[str, dict[str, Any]] = {}
    for plugin in PluginRegistry().list_all():
        schema = plugin.get_train_params_schema()
        for k, v in (schema.get("properties") or {}).items():
            union_props.setdefault(k, v)

    fields: dict[str, _Field] = {k: _component_for_schema(k, union_props[k]) for k in sorted(union_props)}
    field_names = sorted(fields)

    gr.Markdown("## SwanLab")
    sw_mode = gr.Dropdown(label="Mode", choices=["disabled", "local", "cloud"], value="disabled")
    sw_api_key = gr.Textbox(label="API key", type="password", visible=False)
    sw_project = gr.Textbox(label="Project", value="vision-hub")
    sw_exp_name = gr.Textbox(label="Experiment name", value="default")

    output = gr.JSON(label="Submit result")

    def _on_mode_change(mode: str):  # type: ignore[no-untyped-def]
        return gr.update(visible=swanlab_api_key_visible(mode))

    sw_mode.change(_on_mode_change, inputs=[sw_mode], outputs=[sw_api_key])

    hp_cache = gr.State({})
    current_model = gr.State(None)

    def _field_update(field: _Field, spec: dict[str, Any], value: Any):  # type: ignore[no-untyped-def]
        label = spec.get("title") or field.name

        if field.kind == "slider":
            kwargs: dict[str, Any] = {"visible": True, "label": label, "value": value}
            if spec.get("minimum") is not None:
                kwargs["minimum"] = float(spec["minimum"])
            if spec.get("maximum") is not None:
                kwargs["maximum"] = float(spec["maximum"])
            if spec.get("type") == "integer":
                kwargs["step"] = 1
            return gr.update(**kwargs)

        if field.kind == "number":
            kwargs = {"visible": True, "label": label, "value": value}
            if spec.get("minimum") is not None:
                kwargs["minimum"] = float(spec["minimum"])
            if spec.get("maximum") is not None:
                kwargs["maximum"] = float(spec["maximum"])
            return gr.update(**kwargs)

        if field.kind == "dropdown":
            choices = list(spec.get("enum") or [])
            if value not in choices:
                value = spec.get("default") if spec.get("default") in choices else (choices[0] if choices else None)
            return gr.update(visible=True, label=label, choices=choices, value=value)

        if field.kind == "checkbox":
            return gr.update(visible=True, label=label, value=bool(value))

        return gr.update(visible=True, label=label, value=value)

    def _on_model_change(  # type: ignore[no-untyped-def]
        selected_model: str,
        previous_model: str | None,
        cache: dict[str, Any],
        current_task: str,
        *current_hp_values,
    ):
        updated_cache = stash_training_form_state(
            cache,
            model=previous_model,
            task=current_task,
            field_names=field_names,
            field_values=tuple(current_hp_values),
        )

        cached_task, cached_hp = load_training_form_state(updated_cache, model=selected_model)

        try:
            plugin = PluginRegistry().get_by_model(selected_model)
            tasks = plugin.get_supported_tasks()
        except PluginNotFoundError:
            tasks = ["detect"]

        try:
            schema = _get_schema_for_model(selected_model)
        except Exception:
            schema = {}

        props = schema.get("properties") or {}

        task_value = cached_task
        if task_value not in tasks:
            task_value = current_task if current_task in tasks else (tasks[0] if tasks else None)

        updates = []
        for name in field_names:
            field = fields[name]
            spec = props.get(name)
            if spec is None:
                updates.append(gr.update(visible=False))
                continue

            value = cached_hp.get(name)
            if value is None:
                value = spec.get("default")

            updates.append(_field_update(field, spec, value))

        return [gr.update(choices=tasks, value=task_value)] + updates + [updated_cache, selected_model]

    model.change(
        _on_model_change,
        inputs=[
            model,
            current_model,
            hp_cache,
            task,
            *[fields[name].component for name in field_names],
        ],
        outputs=[
            task,
            *[fields[name].component for name in field_names],
            hp_cache,
            current_model,
        ],
    )

    start = gr.Button("Start Training", variant="primary")

    async def _submit(  # type: ignore[no-untyped-def]
        selected_model: str,
        selected_task: str,
        dataset_path: str,
        selected_device: str,
        sw_mode_val: str,
        sw_api_key_val: str,
        sw_project_val: str,
        sw_exp_val: str,
        *hp_values,
    ):
        hp = {k: v for k, v in zip(field_names, hp_values) if v is not None}
        settings = get_settings()
        return await submit_training_job(
            settings=settings,
            model=selected_model,
            task=selected_task,
            dataset=dataset_path,
            device=selected_device,
            params=hp,
            swanlab_mode=sw_mode_val,
            swanlab_api_key=sw_api_key_val,
            swanlab_project=sw_project_val,
            swanlab_experiment_name=sw_exp_val,
        )

    start.click(
        _submit,
        inputs=[
            model,
            task,
            dataset,
            device,
            sw_mode,
            sw_api_key,
            sw_project,
            sw_exp_name,
            *[fields[name].component for name in field_names],
        ],
        outputs=[output],
    )
