from __future__ import annotations

from typing import Any

import gradio as gr

from app.config import Settings, get_settings
from app.plugins import PluginNotFoundError, PluginRegistry
from app.ui.gradio_i18n import localize_headers, t, zh


async def list_experiment_choices(settings: Settings, *, limit: int = 50) -> list[tuple[str, int]]:
    from app.services.training_service import list_jobs

    res = await list_jobs(settings, page=1, page_size=min(100, max(1, int(limit))))
    choices: list[tuple[str, int]] = []
    for item in res.get("items") or []:
        job_id = int(item.get("job_id"))
        model = str(item.get("model") or "")
        status = str(item.get("status") or "")
        label = f"#{job_id} {model} ({zh(status)})"
        choices.append((label, job_id))
    return choices


async def resolve_export_formats(settings: Settings, *, experiment_id: int) -> tuple[str, list[str]]:
    from app.services.training_service import get_job

    job = await get_job(settings, int(experiment_id))
    model = str(job.get("model") or "")
    try:
        plugin = PluginRegistry().get_by_model(model)
        fmts = sorted({str(f).lower() for f in (plugin.get_export_formats() or []) if str(f).strip()})
    except PluginNotFoundError:
        fmts = []
    return model, fmts


async def submit_export(
    settings: Settings,
    *,
    experiment_id: int,
    format: str,
    imgsz: float | None,
    batch: float | None,
    half: bool,
    dynamic: bool,
) -> dict[str, Any]:
    from app.services.export_service import create_export_job

    params: dict[str, Any] = {"half": bool(half), "dynamic": bool(dynamic)}
    if imgsz is not None:
        params["imgsz"] = int(imgsz)
    if batch is not None:
        params["batch"] = int(batch)

    try:
        job = await create_export_job(
            settings,
            experiment_id=int(experiment_id),
            format=str(format),
            params=params,
        )
    except ValueError as e:
        return {"error": str(e)}

    return {"job_id": job.job_id, "task_id": job.task_id, "status": job.status}


async def get_export_history(settings: Settings, *, experiment_id: int) -> list[list[Any]]:
    from app.services.export_service import list_exports

    res = await list_exports(settings, experiment_id=int(experiment_id), page=1, page_size=50)
    rows: list[list[Any]] = []
    for item in res.get("items") or []:
        rows.append(
            [
                item.get("job_id"),
                item.get("format"),
                item.get("status"),
                item.get("file_size"),
                item.get("created_at"),
            ]
        )
    return rows


async def get_download_file(settings: Settings, *, job_id: int) -> str | None:
    from app.services.export_service import get_download_path

    try:
        return await get_download_path(settings, job_id=int(job_id))
    except ValueError:
        return None


async def get_export_status_payload(settings: Settings, *, job_id: int) -> dict[str, Any]:
    from app.services.export_service import get_export_status

    try:
        return await get_export_status(settings, job_id=int(job_id))
    except ValueError as e:
        return {"error": str(e)}


def build_export_page() -> None:
    settings = get_settings()

    with gr.Row():
        experiment = gr.Dropdown(label=t("Experiment"), choices=[], type="value", allow_custom_value=False)
        refresh_exps = gr.Button(t("Refresh experiments"))

    model_name = gr.Textbox(label=t("Model"), interactive=False)

    with gr.Row():
        export_format = gr.Dropdown(label=t("Format"), choices=[], value=None)
        refresh_formats = gr.Button(t("Refresh formats"))

    gr.Markdown(t("## Export Parameters"))
    with gr.Row():
        imgsz = gr.Number(label="imgsz", value=640, precision=0)
        batch = gr.Number(label="batch", value=1, precision=0)
        half = gr.Checkbox(label="half", value=False)
        dynamic = gr.Checkbox(label="dynamic", value=False)

    submit = gr.Button(t("Export"), variant="primary")
    submit_result = gr.JSON(label=t("Submit result"))
    export_job_id = gr.Number(label=t("Export job id"), precision=0, interactive=False)
    export_status = gr.JSON(label=t("Export status"))
    refresh_status = gr.Button(t("Refresh status"))

    gr.Markdown(t("## History"))
    history = gr.Dataframe(
        headers=localize_headers(["job_id", "format", "status", "file_size", "created_at"]),
        datatype=["number", "str", "str", "number", "str"],
        row_count=0,
        col_count=(5, "fixed"),
        interactive=False,
        wrap=True,
    )
    refresh_history = gr.Button(t("Refresh"))

    gr.Markdown(t("## Download"))
    with gr.Row():
        download_job_id = gr.Number(label=t("Export job id"), precision=0)
        download_btn = gr.Button(t("Get download file"))
    download_file = gr.File(label=t("Export file"))

    async def _refresh_experiments():  # type: ignore[no-untyped-def]
        choices = await list_experiment_choices(settings)
        return gr.update(choices=choices)

    refresh_exps.click(_refresh_experiments, inputs=[], outputs=[experiment])

    async def _on_experiment_change(exp_id: int | None):  # type: ignore[no-untyped-def]
        if exp_id is None:
            return gr.update(value=""), gr.update(choices=[], value=None), gr.update(value=[])
        model, fmts = await resolve_export_formats(settings, experiment_id=int(exp_id))
        fmt_value = fmts[0] if fmts else None
        rows = await get_export_history(settings, experiment_id=int(exp_id))
        return (
            gr.update(value=model),
            gr.update(choices=fmts, value=fmt_value),
            gr.update(value=rows),
        )

    experiment.change(_on_experiment_change, inputs=[experiment], outputs=[model_name, export_format, history])

    async def _refresh_formats(exp_id: int | None):  # type: ignore[no-untyped-def]
        if exp_id is None:
            return gr.update(choices=[], value=None)
        _model, fmts = await resolve_export_formats(settings, experiment_id=int(exp_id))
        return gr.update(choices=fmts, value=(fmts[0] if fmts else None))

    refresh_formats.click(_refresh_formats, inputs=[experiment], outputs=[export_format])

    async def _submit(  # type: ignore[no-untyped-def]
        exp_id: int | None,
        fmt: str | None,
        imgsz_val: float | None,
        batch_val: float | None,
        half_val: bool,
        dynamic_val: bool,
    ):
        if exp_id is None:
            err = {"error": "Experiment not selected"}
            return err, None, err
        if not fmt:
            err = {"error": "Export format not selected"}
            return err, None, err
        res = await submit_export(
            settings,
            experiment_id=int(exp_id),
            format=str(fmt),
            imgsz=imgsz_val,
            batch=batch_val,
            half=half_val,
            dynamic=dynamic_val,
        )
        job_id = res.get("job_id") if isinstance(res, dict) else None
        return res, job_id, res

    submit.click(
        _submit,
        inputs=[experiment, export_format, imgsz, batch, half, dynamic],
        outputs=[submit_result, export_job_id, export_status],
    )

    async def _refresh_status(job_id: float | None):  # type: ignore[no-untyped-def]
        if job_id is None:
            return {}
        return await get_export_status_payload(settings, job_id=int(job_id))

    refresh_status.click(_refresh_status, inputs=[export_job_id], outputs=[export_status])

    async def _refresh_history(exp_id: int | None):  # type: ignore[no-untyped-def]
        if exp_id is None:
            return gr.update(value=[])
        rows = await get_export_history(settings, experiment_id=int(exp_id))
        return gr.update(value=rows)

    refresh_history.click(_refresh_history, inputs=[experiment], outputs=[history])

    async def _download(job_id: float | None):  # type: ignore[no-untyped-def]
        if job_id is None:
            return None
        return await get_download_file(settings, job_id=int(job_id))

    download_btn.click(_download, inputs=[download_job_id], outputs=[download_file])
