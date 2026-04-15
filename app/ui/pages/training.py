from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gradio as gr

from app.config import Settings, get_settings
from app.core.device import DeviceManager
from app.plugins import PluginNotFoundError, PluginRegistry
from app.ui.components.model_selector import render_model_selector
from app.ui.gradio_i18n import localize_choices, localize_text, normalize_localized_value, t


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
                label=localize_text(str(title)),
                info=localize_text(str(description)) if description else None,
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
                label=localize_text(str(title)),
                info=localize_text(str(description)) if description else None,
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
                label=localize_text(str(title)),
                info=localize_text(str(description)) if description else None,
                value=bool(default) if default is not None else False,
                visible=False,
            ),
        )

    if kind == "dropdown":
        return _Field(
            name=name,
            kind=kind,
            component=gr.Dropdown(
                label=localize_text(str(title)),
                info=localize_text(str(description)) if description else None,
                choices=localize_choices(list(spec.get("enum") or [])),
                value=default,
                filterable=False,
                visible=False,
            ),
        )

    return _Field(
        name=name,
        kind=kind,
        component=gr.Textbox(
            label=localize_text(str(title)),
            info=localize_text(str(description)) if description else None,
            value=default,
            visible=False,
        ),
    )


def swanlab_api_key_visible(mode: str) -> bool:
    normalized = normalize_localized_value(mode, ["disabled", "local", "cloud"])
    return normalized == "cloud"


def validate_swanlab_api_key(mode: str, api_key: str) -> str | None:
    normalized = normalize_localized_value(mode, ["disabled", "local", "cloud"])
    if normalized != "cloud":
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
    allowed_modes = ["disabled", "local", "cloud"]
    normalized_mode = normalize_localized_value(swanlab_mode, allowed_modes)
    if isinstance(normalized_mode, str) and normalized_mode in allowed_modes:
        swanlab_mode = normalized_mode
    else:
        return {"error": f"Invalid SwanLab mode: {swanlab_mode!r}. Supported modes: {allowed_modes}"}

    try:
        plugin = PluginRegistry().get_by_model(model)
        supported_tasks = plugin.get_supported_tasks()
    except PluginNotFoundError:
        supported_tasks = ["detect"]

    normalized_task = normalize_localized_value(task, supported_tasks)
    if isinstance(normalized_task, str) and normalized_task in supported_tasks:
        task = normalized_task
    else:
        return {"error": f"Invalid task: {task!r}. Supported tasks: {supported_tasks}"}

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

    try:
        job = await create_training_job(
            settings,
            model=model,
            task=task,
            dataset=dataset,
            device=device,
            params=params,
            swanlab=swanlab,
        )
    except ValueError as e:
        return {"error": str(e)}
    return {"job_id": job.job_id, "task_id": job.task_id, "status": job.status}


def build_training_page() -> None:
    model = render_model_selector()
    task = gr.Dropdown(label=t("Task"), choices=localize_choices(["detect"]), value="detect", allow_custom_value=True)
    dataset = gr.Textbox(label=t("Dataset path"), placeholder=t("Path to dataset yaml/folder"))
    device = gr.Dropdown(label=t("Device"), choices=_device_choices(), value="cpu")

    gr.Markdown(t("## Hyperparameters"))
    # Build a union of schema fields across currently-registered plugins (best-effort).
    union_props: dict[str, dict[str, Any]] = {}
    for plugin in PluginRegistry().list_all():
        schema = plugin.get_train_params_schema()
        for k, v in (schema.get("properties") or {}).items():
            union_props.setdefault(k, v)

    fields: dict[str, _Field] = {k: _component_for_schema(k, union_props[k]) for k in sorted(union_props)}
    field_names = sorted(fields)

    gr.Markdown(t("## SwanLab"))
    sw_mode = gr.Dropdown(
        label=t("Mode"),
        choices=localize_choices(["disabled", "local", "cloud"]),
        value="disabled",
        allow_custom_value=True,
    )
    sw_api_key = gr.Textbox(label=t("API key"), type="password", visible=False)
    sw_project = gr.Textbox(label=t("Project"), value="vision-hub")
    sw_exp_name = gr.Textbox(label=t("Experiment name"), value="default")

    output = gr.JSON(label=t("Submit result"))

    def _on_mode_change(mode: str):  # type: ignore[no-untyped-def]
        return gr.update(visible=swanlab_api_key_visible(mode))

    sw_mode.change(_on_mode_change, inputs=[sw_mode], outputs=[sw_api_key])

    hp_cache = gr.State({})
    current_model = gr.State(None)

    def _field_update(field: _Field, spec: dict[str, Any], value: Any):  # type: ignore[no-untyped-def]
        label = spec.get("title") or field.name
        description = spec.get("description")

        if field.kind == "slider":
            kwargs: dict[str, Any] = {"visible": True, "label": localize_text(str(label)), "value": value}
            if description:
                kwargs["info"] = localize_text(str(description))
            if spec.get("minimum") is not None:
                kwargs["minimum"] = float(spec["minimum"])
            if spec.get("maximum") is not None:
                kwargs["maximum"] = float(spec["maximum"])
            if spec.get("type") == "integer":
                kwargs["step"] = 1
            return gr.update(**kwargs)

        if field.kind == "number":
            kwargs = {"visible": True, "label": localize_text(str(label)), "value": value}
            if description:
                kwargs["info"] = localize_text(str(description))
            if spec.get("minimum") is not None:
                kwargs["minimum"] = float(spec["minimum"])
            if spec.get("maximum") is not None:
                kwargs["maximum"] = float(spec["maximum"])
            return gr.update(**kwargs)

        if field.kind == "dropdown":
            choices = list(spec.get("enum") or [])
            if value not in choices:
                value = spec.get("default") if spec.get("default") in choices else (choices[0] if choices else None)
            kwargs = {
                "visible": True,
                "label": localize_text(str(label)),
                "choices": localize_choices(choices),
                "value": value,
            }
            if description:
                kwargs["info"] = localize_text(str(description))
            return gr.update(**kwargs)

        if field.kind == "checkbox":
            kwargs = {"visible": True, "label": localize_text(str(label)), "value": bool(value)}
            if description:
                kwargs["info"] = localize_text(str(description))
            return gr.update(**kwargs)

        kwargs = {"visible": True, "label": localize_text(str(label)), "value": value}
        if description:
            kwargs["info"] = localize_text(str(description))
        return gr.update(**kwargs)

    def _on_model_change(  # type: ignore[no-untyped-def]
        selected_model: str,
        previous_model: str | None,
        cache: dict[str, Any],
        current_task: str,
        *current_hp_values,
    ):
        normalized_current_task = current_task
        if previous_model:
            try:
                prev_plugin = PluginRegistry().get_by_model(previous_model)
                prev_tasks = prev_plugin.get_supported_tasks()
            except PluginNotFoundError:
                prev_tasks = ["detect"]

            normalized = normalize_localized_value(current_task, prev_tasks)
            if isinstance(normalized, str):
                normalized_current_task = normalized

        updated_cache = stash_training_form_state(
            cache,
            model=previous_model,
            task=normalized_current_task,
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

        normalized_cached_task = cached_task
        if cached_task:
            normalized = normalize_localized_value(cached_task, tasks)
            if isinstance(normalized, str):
                normalized_cached_task = normalized

        normalized_task_fallback = normalized_current_task
        normalized = normalize_localized_value(normalized_task_fallback, tasks)
        if isinstance(normalized, str):
            normalized_task_fallback = normalized

        task_value = normalized_cached_task
        if task_value not in tasks:
            task_value = normalized_task_fallback if normalized_task_fallback in tasks else (tasks[0] if tasks else None)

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

        return [gr.update(choices=localize_choices(tasks), value=task_value)] + updates + [updated_cache, selected_model]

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

    start = gr.Button(t("Start Training"), variant="primary")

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
