from __future__ import annotations

import json
from typing import Any

import gradio as gr

from app.config import Settings, get_settings


async def resolve_system_owner_id(settings: Settings) -> int:
    from sqlalchemy import select

    from app.models import User
    from app.models.base import Base
    from app.models.db import create_engine, create_session_maker

    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with session_maker() as session:
        user = await session.scalar(select(User).where(User.username == "system"))
        owner_id = int(user.id) if user is not None else 0

    await engine.dispose()
    return owner_id


async def list_project_choices(settings: Settings) -> list[tuple[str, int]]:
    from app.services.project_service import list_projects

    owner_id = await resolve_system_owner_id(settings)
    res = await list_projects(settings, owner_id=owner_id, include_archived=False, page=1, page_size=100)
    # list_projects is owner-scoped; UI is currently single-user/system oriented, so accept best-effort fallback.
    items = res.get("items") or []
    choices: list[tuple[str, int]] = []
    for it in items:
        try:
            pid = int(it.get("project_id"))
        except Exception:
            continue
        name = str(it.get("name") or f"project-{pid}")
        status = str(it.get("status") or "")
        choices.append((f"#{pid} {name} ({status})", pid))
    return choices


async def load_experiments(
    settings: Settings,
    *,
    owner_id: int,
    project_id: int | None,
    status: str | None,
    model: str | None,
    task: str | None,
    metric_sort_key: str | None,
    sort_order: str,
) -> tuple[list[list[Any]], dict[str, Any]]:
    from app.services.project_service import list_experiments

    if int(owner_id) == 0:
        owner_id = await resolve_system_owner_id(settings)

    sort_by = None
    if metric_sort_key and metric_sort_key.strip():
        sort_by = f"metric:{metric_sort_key.strip()}"

    res = await list_experiments(
        settings,
        owner_id=int(owner_id),
        project_id=int(project_id) if project_id is not None else None,
        status=status or None,
        model=model or None,
        task=task or None,
        sort_by=sort_by,
        sort_order=sort_order,
        page=1,
        page_size=100,
    )

    rows: list[list[Any]] = []
    for it in res.get("items") or []:
        rows.append(
            [
                it.get("experiment_id"),
                it.get("project_id"),
                it.get("model"),
                it.get("task"),
                it.get("status"),
                it.get("created_at"),
                it.get("updated_at"),
                json.dumps(it.get("metrics") or {}, ensure_ascii=False),
            ]
        )
    info = {"total": res.get("total"), "returned": len(rows)}
    return rows, info


def build_experiments_page() -> None:
    settings = get_settings()

    # NOTE: Auth-aware UI will be added later; for now resolve the system owner id on demand.
    owner_id = gr.State(0)

    with gr.Row():
        project = gr.Number(label="Project id (optional)", precision=0)
        status = gr.Dropdown(
            label="Status",
            choices=["", "running", "completed", "failed", "queued", "cancelled", "cancelling"],
            value="",
        )

    with gr.Row():
        model = gr.Textbox(label="Model (optional)")
        task = gr.Dropdown(label="Task", choices=["", "detect", "segment", "pose", "classify", "obb"], value="")

    with gr.Row():
        metric_sort_key = gr.Textbox(label="Metric sort key (optional)", placeholder="e.g. metrics/mAP50-95(B)")
        sort_order = gr.Dropdown(label="Sort order", choices=["desc", "asc"], value="desc")
        refresh = gr.Button("Refresh", variant="primary")

    table = gr.Dataframe(
        headers=["experiment_id", "project_id", "model", "task", "status", "created_at", "updated_at", "metrics_json"],
        datatype=["number", "number", "str", "str", "str", "str", "str", "str"],
        row_count=(0, "dynamic"),
        col_count=(8, "fixed"),
        interactive=False,
        wrap=True,
    )
    info = gr.JSON(label="Info")

    async def _refresh(owner: int, project_id: float | None, status_val: str, model_val: str, task_val: str, metric_key: str, order: str):  # type: ignore[no-untyped-def]
        pid = int(project_id) if project_id is not None and project_id > 0 else None
        rows, meta = await load_experiments(
            settings,
            owner_id=int(owner),
            project_id=pid,
            status=status_val,
            model=model_val.strip() if model_val else None,
            task=task_val,
            metric_sort_key=metric_key,
            sort_order=order,
        )
        return rows, meta

    refresh.click(_refresh, inputs=[owner_id, project, status, model, task, metric_sort_key, sort_order], outputs=[table, info])
