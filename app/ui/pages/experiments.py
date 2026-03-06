from __future__ import annotations

import difflib
import json
from typing import Any

import gradio as gr
import pandas as pd

from app.config import Settings, get_settings
from app.ui.components.metric_chart import extract_core_metrics, new_metrics_history, render_metrics_plot, update_metrics_history
from app.ui.gradio_i18n import localize_choices, localize_headers, normalize_localized_value, t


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


def _parse_experiment_ids(raw: str) -> list[int]:
    ids: list[int] = []
    for part in (raw or "").replace("\n", ",").split(","):
        p = part.strip()
        if not p:
            continue
        try:
            v = int(p)
        except Exception:
            continue
        if v > 0 and v not in ids:
            ids.append(v)
    return ids


def _core_metrics_table(experiments: list[dict[str, Any]]) -> pd.DataFrame:
    metrics = ["loss", "map", "precision", "recall"]
    rows: list[dict[str, Any]] = []
    for m in metrics:
        row: dict[str, Any] = {"metric": m}
        for exp in experiments:
            exp_id = int(exp.get("experiment_id") or 0)
            core = extract_core_metrics(exp.get("metrics") or {})
            row[str(exp_id)] = core.get(m)
        rows.append(row)
    return pd.DataFrame(rows)


def _config_diffs(experiments: list[dict[str, Any]]) -> str:
    if len(experiments) < 2:
        return ""

    base = experiments[0]
    base_id = int(base.get("experiment_id") or 0)
    base_text = json.dumps(base.get("config") or {}, ensure_ascii=False, sort_keys=True, indent=2).splitlines(
        keepends=True
    )

    diffs: list[str] = []
    for exp in experiments[1:]:
        exp_id = int(exp.get("experiment_id") or 0)
        text = json.dumps(exp.get("config") or {}, ensure_ascii=False, sort_keys=True, indent=2).splitlines(
            keepends=True
        )
        diff = difflib.unified_diff(
            base_text,
            text,
            fromfile=f"exp_{base_id}.config",
            tofile=f"exp_{exp_id}.config",
        )
        diffs.append("".join(diff) or f"(no config differences vs exp_{base_id} for exp_{exp_id})\n")

    return "\n\n".join(diffs).strip() + "\n"


async def _load_metrics_history_from_redis(settings: Settings, *, task_id: str) -> dict[str, list[float]]:
    history = new_metrics_history()

    try:
        import redis.asyncio as redis_async

        redis_client = redis_async.from_url(settings.redis_url)
    except Exception:
        return history

    key = f"training:{task_id}:metrics:history"
    try:
        items = await redis_client.lrange(key, -2000, -1)
        for item in items:
            if isinstance(item, (bytes, bytearray)):
                raw = item.decode("utf-8", errors="replace")
            else:
                raw = str(item)

            try:
                evt = json.loads(raw)
            except Exception:
                continue
            if not isinstance(evt, dict) or evt.get("event") != "metrics":
                continue

            step = evt.get("step")
            metrics = evt.get("metrics")
            if isinstance(step, int) and isinstance(metrics, dict):
                update_metrics_history(history, step=step, metrics=metrics)
    except Exception:
        pass
    finally:
        try:
            await redis_client.close()
        except Exception:
            pass

    return history


def _render_overlay_plot(histories: dict[int, dict[str, list[float]]]):
    import matplotlib.pyplot as plt

    fig, (ax_loss, ax_map) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)

    for exp_id, hist in histories.items():
        steps = hist.get("step") or []
        if not steps:
            continue
        ax_loss.plot(steps, hist.get("loss") or [], label=f"exp {exp_id}")
        ax_map.plot(steps, hist.get("map") or [], label=f"exp {exp_id}")

    ax_loss.set_ylabel("loss")
    ax_loss.grid(True, alpha=0.3)
    if ax_loss.lines:
        ax_loss.legend(loc="best")

    ax_map.set_ylabel("mAP")
    ax_map.set_xlabel("epoch")
    ax_map.grid(True, alpha=0.3)
    if ax_map.lines:
        ax_map.legend(loc="best")

    fig.tight_layout()
    return fig


async def compare_experiments(
    settings: Settings,
    *,
    owner_id: int,
    experiment_ids_raw: str,
) -> tuple[pd.DataFrame, Any, str, dict[str, Any]]:
    from app.services.project_service import get_experiments_by_ids

    ids = _parse_experiment_ids(experiment_ids_raw)
    if len(ids) < 2:
        return pd.DataFrame([{"error": "Provide 2+ experiment IDs"}]), None, "", {"error": "need 2+ ids"}

    experiments = await get_experiments_by_ids(settings, owner_id=int(owner_id), experiment_ids=ids)
    if len(experiments) < 2:
        return pd.DataFrame([{"error": "Experiments not found"}]), None, "", {"requested": ids, "returned": len(experiments)}

    metrics_df = _core_metrics_table(experiments)
    diffs = _config_diffs(experiments)

    histories: dict[int, dict[str, list[float]]] = {}
    for exp in experiments:
        exp_id = int(exp.get("experiment_id") or 0)
        task_id = exp.get("celery_task_id")
        if not task_id:
            continue
        hist = await _load_metrics_history_from_redis(settings, task_id=str(task_id))
        if hist.get("step"):
            histories[exp_id] = hist

    plot = _render_overlay_plot(histories) if histories else render_metrics_plot(new_metrics_history())
    info = {
        "requested_ids": ids,
        "returned": len(experiments),
        "with_history": sorted(list(histories.keys())),
    }
    return metrics_df, plot, diffs, info


async def load_audit_logs(
    settings: Settings,
    *,
    page: int,
    page_size: int,
    user_id: int | None,
    action_prefix: str | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    from app.services.audit_log_service import list_audit_logs

    res = await list_audit_logs(
        settings,
        page=int(page),
        page_size=int(page_size),
        user_id=int(user_id) if user_id is not None and user_id > 0 else None,
        action_prefix=action_prefix.strip() if action_prefix else None,
    )

    rows: list[dict[str, Any]] = []
    for it in res.get("items") or []:
        rows.append(
            {
                "audit_id": it.get("audit_id"),
                "timestamp": it.get("timestamp"),
                "username": it.get("username"),
                "action_type": it.get("action_type"),
                "details_json": json.dumps(it.get("details") or {}, ensure_ascii=False),
            }
        )

    df = pd.DataFrame(rows)
    info = {"total": res.get("total"), "returned": len(rows), "page": res.get("page"), "page_size": res.get("page_size")}
    return df, info


def build_experiments_page() -> None:
    settings = get_settings()

    # NOTE: Auth-aware UI will be added later; for now resolve the system owner id on demand.
    owner_id = gr.State(0)

    with gr.Tabs():
        with gr.TabItem(t("Browse")):
            with gr.Row():
                project = gr.Number(label=t("Project id (optional)"), precision=0)
                status = gr.Dropdown(
                    label=t("Status"),
                    choices=localize_choices(["", "running", "completed", "failed", "queued", "cancelled", "cancelling"]),
                    value="",
                    allow_custom_value=True,
                )

            with gr.Row():
                model = gr.Textbox(label=t("Model (optional)"))
                task = gr.Dropdown(
                    label=t("Task"),
                    choices=localize_choices(["", "detect", "segment", "pose", "classify", "obb"]),
                    value="",
                    allow_custom_value=True,
                )

            with gr.Row():
                metric_sort_key = gr.Textbox(label=t("Metric sort key (optional)"), placeholder=t("e.g. metrics/mAP50-95(B)"))
                sort_order = gr.Dropdown(
                    label=t("Sort order"),
                    choices=localize_choices(["desc", "asc"]),
                    value="desc",
                    allow_custom_value=True,
                )
                refresh = gr.Button(t("Refresh"), variant="primary")

            table = gr.Dataframe(
                headers=localize_headers(["experiment_id", "project_id", "model", "task", "status", "created_at", "updated_at", "metrics_json"]),
                datatype=["number", "number", "str", "str", "str", "str", "str", "str"],
                row_count=(0, "dynamic"),
                col_count=(8, "fixed"),
                interactive=False,
                wrap=True,
            )
            info = gr.JSON(label=t("Info"))

            async def _refresh(owner: int, project_id: float | None, status_val: str, model_val: str, task_val: str, metric_key: str, order: str):  # type: ignore[no-untyped-def]
                pid = int(project_id) if project_id is not None and project_id > 0 else None

                allowed_status = ["", "running", "completed", "failed", "queued", "cancelled", "cancelling"]
                normalized_status = normalize_localized_value(status_val, allowed_status)
                status_val = normalized_status if isinstance(normalized_status, str) and normalized_status in allowed_status else ""

                allowed_tasks = ["", "detect", "segment", "pose", "classify", "obb"]
                normalized_task = normalize_localized_value(task_val, allowed_tasks)
                task_val = normalized_task if isinstance(normalized_task, str) and normalized_task in allowed_tasks else ""

                allowed_orders = ["desc", "asc"]
                normalized_order = normalize_localized_value(order, allowed_orders)
                order = normalized_order if isinstance(normalized_order, str) and normalized_order in allowed_orders else "desc"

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

            refresh.click(
                _refresh,
                inputs=[owner_id, project, status, model, task, metric_sort_key, sort_order],
                outputs=[table, info],
            )

        with gr.TabItem(t("Compare")):
            gr.Markdown(t("Enter 2+ experiment IDs to compare core metrics, overlay curves, and diff configs."))
            exp_ids = gr.Textbox(label=t("Experiment IDs (comma separated)"), placeholder=t("e.g. 12, 15, 19"))
            compare_btn = gr.Button(t("Compare"), variant="primary")

            metrics_df = gr.Dataframe(label=t("Core metrics"), interactive=False, wrap=True)
            plot = gr.Plot(label=t("Overlay curves (loss + mAP)"))
            diff = gr.Code(label=t("Config diffs"))
            compare_info = gr.JSON(label=t("Info"))

            async def _compare(owner: int, raw_ids: str):  # type: ignore[no-untyped-def]
                resolved_owner = int(owner) if int(owner) != 0 else await resolve_system_owner_id(settings)
                df, fig, diffs, info = await compare_experiments(
                    settings,
                    owner_id=resolved_owner,
                    experiment_ids_raw=raw_ids,
                )
                return df, fig, diffs, info

            compare_btn.click(_compare, inputs=[owner_id, exp_ids], outputs=[metrics_df, plot, diff, compare_info])

        with gr.TabItem(t("Audit Logs")):
            with gr.Row():
                page = gr.Number(label=t("Page"), precision=0, value=1)
                page_size = gr.Number(label=t("Page size"), precision=0, value=50)

            with gr.Row():
                user_filter = gr.Number(label=t("User id (optional)"), precision=0, value=0)
                action_prefix = gr.Textbox(label=t("Action prefix (optional)"), placeholder=t("e.g. training."))
                audit_refresh = gr.Button(t("Refresh"), variant="primary")

            logs_df = gr.Dataframe(label=t("Audit logs"), interactive=False, wrap=True)
            audit_info = gr.JSON(label=t("Info"))

            async def _audit(page_val: float, page_size_val: float, user_id_val: float, action_prefix_val: str):  # type: ignore[no-untyped-def]
                uid = int(user_id_val) if user_id_val and user_id_val > 0 else None
                df, info = await load_audit_logs(
                    settings,
                    page=int(page_val),
                    page_size=int(page_size_val),
                    user_id=uid,
                    action_prefix=action_prefix_val,
                )
                return df, info

            audit_refresh.click(_audit, inputs=[page, page_size, user_filter, action_prefix], outputs=[logs_df, audit_info])
