from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncIterator

import gradio as gr

from app.config import Settings, get_settings
from app.services import training_service
from app.ui.components.log_viewer import build_log_viewer
from app.ui.components.metric_chart import new_metrics_history, render_metrics_plot, update_metrics_history
from app.ui.gradio_i18n import t, ts


def _decode_redis_item(item: Any) -> str:
    if isinstance(item, (bytes, bytearray)):
        return item.decode("utf-8", errors="replace")
    return str(item)


def _parse_json_event(raw: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(raw)
    except Exception:
        return None
    if isinstance(obj, dict):
        return obj
    return None


def _append_log(log_lines: list[str], raw: str, *, max_lines: int = 300) -> list[str]:
    log_lines.append(raw)
    if len(log_lines) > max_lines:
        del log_lines[: len(log_lines) - max_lines]
    return log_lines


def _status_from_event(event: dict[str, Any]) -> str | None:
    name = str(event.get("event") or "")
    if name in {"started", "queued"}:
        return "running" if name == "started" else "queued"
    if name in {"completed", "failed", "cancelled"}:
        return name
    if name == "cancel_requested":
        return "cancelling"
    return None


async def resolve_monitoring_info(
    settings: Settings,
    *,
    job_id: int | None,
    task_id: str | None,
) -> tuple[str, int | None, str | None]:
    resolved_task_id = (task_id or "").strip() or None
    total_epochs: int | None = None
    status: str | None = None

    if job_id is not None:
        job = await training_service.get_job(settings, int(job_id))
        status = str(job.get("status") or "") or None
        cfg = job.get("config") or {}

        resolved_task_id = resolved_task_id or str(cfg.get("celery_task_id") or "").strip() or None

        params = (cfg.get("params") or {}) if isinstance(cfg, dict) else {}
        epochs = params.get("epochs") if isinstance(params, dict) else None
        if isinstance(epochs, int):
            total_epochs = epochs

    if not resolved_task_id:
        raise ValueError("Task ID is required (or provide a valid Job ID to resolve it).")

    return resolved_task_id, total_epochs, status


async def stream_training_monitor(
    settings: Settings,
    *,
    job_id: int | None,
    task_id: str | None,
    idle_timeout_s: float = 60.0,
) -> AsyncIterator[tuple[str, int, Any, str, str]]:
    """
    Yield (status, progress_pct, plot_figure, logs_text, resolved_task_id).
    """
    try:
        resolved_task_id, total_epochs, status = await resolve_monitoring_info(
            settings,
            job_id=job_id,
            task_id=task_id,
        )
    except ValueError as e:
        yield ("error", 0, render_metrics_plot(new_metrics_history()), str(e), "")
        return

    import redis.asyncio as redis_async

    redis_client = redis_async.from_url(settings.redis_url)
    pubsub = redis_client.pubsub()

    log_channel = f"training:{resolved_task_id}:logs"
    metric_channel = f"training:{resolved_task_id}:metrics"
    log_history_key = f"{log_channel}:history"
    metric_history_key = f"{metric_channel}:history"

    log_lines: list[str] = []
    history = new_metrics_history()
    progress_pct = 0

    def _update_progress(step: int | None) -> int:
        if step is None or total_epochs is None or total_epochs <= 0:
            return progress_pct
        return max(0, min(100, int(100 * float(step + 1) / float(total_epochs))))

    try:
        # Seed from history.
        try:
            for item in await redis_client.lrange(log_history_key, -200, -1):
                raw = _decode_redis_item(item)
                evt = _parse_json_event(raw)
                if evt and evt.get("event") == "metrics":
                    continue
                _append_log(log_lines, raw)
        except Exception:
            pass

        try:
            for item in await redis_client.lrange(metric_history_key, -200, -1):
                raw = _decode_redis_item(item)
                evt = _parse_json_event(raw)
                if not evt or evt.get("event") != "metrics":
                    continue
                step = evt.get("step")
                metrics = evt.get("metrics")
                if isinstance(step, int) and isinstance(metrics, dict):
                    update_metrics_history(history, step=step, metrics=metrics)
                    progress_pct = _update_progress(step)
        except Exception:
            pass

        plot = render_metrics_plot(history)
        logs_text = "\n".join(log_lines)
        yield (status or "connected", progress_pct, plot, logs_text, resolved_task_id)

        await pubsub.subscribe(log_channel, metric_channel)
        last_message_at = time.monotonic()

        while True:
            msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if not msg:
                await asyncio.sleep(0.1)
                if time.monotonic() - last_message_at > float(idle_timeout_s):
                    yield ("idle_timeout", progress_pct, plot, logs_text, resolved_task_id)
                    break
                continue

            last_message_at = time.monotonic()
            if msg.get("type") != "message":
                continue

            raw = _decode_redis_item(msg.get("data"))
            evt = _parse_json_event(raw)

            if evt and evt.get("event") == "metrics":
                step = evt.get("step")
                metrics = evt.get("metrics")
                if isinstance(step, int) and isinstance(metrics, dict):
                    update_metrics_history(history, step=step, metrics=metrics)
                    progress_pct = _update_progress(step)
                    plot = render_metrics_plot(history)
            else:
                _append_log(log_lines, raw)
                logs_text = "\n".join(log_lines)
                if evt:
                    s = _status_from_event(evt)
                    if s:
                        status = s
                        if s in {"completed", "failed", "cancelled"}:
                            yield (status, progress_pct, plot, logs_text, resolved_task_id)
                            break

            yield (status or "running", progress_pct, plot, logs_text, resolved_task_id)
    finally:
        try:
            await pubsub.unsubscribe(log_channel, metric_channel)
        except Exception:
            pass
        try:
            await pubsub.close()
        except Exception:
            pass
        try:
            await redis_client.close()
        except Exception:
            pass


async def cancel_training_job(settings: Settings, *, job_id: int) -> dict[str, Any]:
    return await training_service.cancel_job(settings, job_id=int(job_id))


def build_training_monitor_page() -> None:
    gr.Markdown(t("## Monitor"))
    gr.Markdown(t("Provide a Job ID (recommended) or a Task ID to start monitoring."))

    with gr.Row():
        job_id = gr.Number(label=t("Job ID"), precision=0, minimum=1)
        task_id = gr.Textbox(label=t("Task ID"), placeholder=t("Celery task id (optional if Job ID is set)"))

    with gr.Row():
        start = gr.Button(t("Start Monitor"), variant="primary")
        cancel = gr.Button(t("Cancel Training"), variant="stop")

    status = gr.Textbox(label=t("Status"), value="", interactive=False)
    slider_kwargs = {
        "label": t("Progress (%)"),
        "minimum": 0,
        "maximum": 100,
        "value": 0,
        "step": 1,
        "interactive": False,
    }
    try:
        progress = gr.Slider(**slider_kwargs, show_reset_button=False)
    except TypeError:
        progress = gr.Slider(**slider_kwargs)
    plot = gr.Plot(label=t("Loss / Metrics"))
    logs = build_log_viewer(lines=18)

    async def _monitor(job_id_val: float | None, task_id_val: str):  # type: ignore[no-untyped-def]
        settings = get_settings()
        async for s, p, fig, txt, resolved_task_id in stream_training_monitor(
            settings,
            job_id=int(job_id_val) if job_id_val is not None else None,
            task_id=task_id_val,
        ):
            yield (
                ts(s),
                p,
                fig,
                txt,
                gr.update(value=resolved_task_id),
            )

    start.click(_monitor, inputs=[job_id, task_id], outputs=[status, progress, plot, logs, task_id])

    async def _cancel(job_id_val: float | None):  # type: ignore[no-untyped-def]
        if job_id_val is None:
            return {"error": "Job ID required to cancel"}
        settings = get_settings()
        return await cancel_training_job(settings, job_id=int(job_id_val))

    cancel_result = gr.JSON(label=t("Cancel result"))
    cancel.click(_cancel, inputs=[job_id], outputs=[cancel_result])
