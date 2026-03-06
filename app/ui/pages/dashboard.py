from __future__ import annotations

import asyncio
import html
from typing import Any

import gradio as gr

from app.config import Settings, get_settings
from app.core.device import DeviceManager
from app.ui.gradio_i18n import t, ts


def _status_color(status: str) -> str:
    status = (status or "").lower()
    if status in {"running"}:
        return "#2563eb"  # blue
    if status in {"queued"}:
        return "#f59e0b"  # amber
    if status in {"completed"}:
        return "#16a34a"  # green
    if status in {"failed"}:
        return "#dc2626"  # red
    if status in {"cancelled", "cancelling"}:
        return "#6b7280"  # gray
    return "#111827"


def render_status_badge(status: str) -> str:
    color = _status_color(status)
    label = html.escape(status or "unknown")
    return (
        f"<span style='display:inline-block;padding:2px 8px;border-radius:9999px;"
        f"background:{color};color:white;font-size:12px'>{label}</span>"
    )


def get_device_summary() -> list[dict[str, Any]]:
    dm = DeviceManager()
    devices = []
    for d in dm.get_available_devices():
        item: dict[str, Any] = {
            "id": d.id,
            "type": d.type,
            "name": d.name,
            "memory_total": d.memory_total,
            "memory_free": d.memory_free,
        }
        if d.type == "gpu" and d.id.startswith("cuda:"):
            try:
                from app.utils.gpu_utils import get_gpu_utilization

                idx = int(d.id.split(":", 1)[1])
                item |= get_gpu_utilization(idx)
            except Exception:
                item["utilization_gpu"] = None
        devices.append(item)
    return devices


async def fetch_recent_training_jobs(settings: Settings, *, limit: int = 10) -> list[dict[str, Any]]:
    from app.services.training_service import list_jobs

    res = await list_jobs(settings, page=1, page_size=min(50, max(1, int(limit))))
    return list(res.get("items") or [])[: int(limit)]


def render_recent_jobs_html(jobs: list[dict[str, Any]]) -> str:
    if not jobs:
        return "<div>No recent jobs.</div>"

    rows = []
    for j in jobs:
        job_id = html.escape(str(j.get("job_id")))
        model = html.escape(str(j.get("model") or ""))
        task = html.escape(str(j.get("task") or ""))
        status = str(j.get("status") or "unknown")
        badge = render_status_badge(status)
        rows.append(
            "<div style='display:flex;gap:8px;align-items:center;margin:6px 0'>"
            f"<code>#{job_id}</code> <span>{model}</span> "
            f"<span style='color:#6b7280'>{task}</span> {badge}</div>"
        )
    return "\n".join(rows)


def count_active_jobs(jobs: list[dict[str, Any]]) -> int:
    active = {"running", "queued", "cancelling"}
    return sum(1 for j in jobs if str(j.get("status") or "").lower() in active)


def build_dashboard_page() -> None:
    settings = get_settings()

    def _jobs_sync() -> list[dict[str, Any]]:  # type: ignore[no-untyped-def]
        try:
            return asyncio.run(fetch_recent_training_jobs(settings, limit=10))
        except RuntimeError:
            # If an event loop is already running, fall back to empty.
            return []

    gr.Markdown(t("## System Status"))
    gr.JSON(label=t("Devices"), value=get_device_summary, every=5, open=False)

    with gr.Row():
        active_jobs = gr.Number(
            label=t("Active training jobs"),
            precision=0,
            interactive=False,
            value=lambda: count_active_jobs(_jobs_sync()),
            every=5,
        )

    gr.Markdown(t("## Recent Activity"))
    recent_html = gr.HTML(value=lambda: render_recent_jobs_html(_jobs_sync()), every=5)

    gr.Markdown(t("## Quick Start"))
    with gr.Row():
        go_train = gr.Button(t("Training"), variant="secondary")
        go_infer = gr.Button(t("Inference"), variant="secondary")
    quick_msg = gr.Markdown(t("Use the tabs above to switch to Training or Inference."))

    def _train_msg():  # type: ignore[no-untyped-def]
        return ts("Go to the **Training** tab → **Configuration** to start a job.")

    def _infer_msg():  # type: ignore[no-untyped-def]
        return ts("Go to the **Inference** tab to run image/video/batch inference.")

    go_train.click(_train_msg, inputs=[], outputs=[quick_msg])
    go_infer.click(_infer_msg, inputs=[], outputs=[quick_msg])
