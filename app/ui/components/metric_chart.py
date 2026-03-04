from __future__ import annotations

import math
from typing import Any


def new_metrics_history() -> dict[str, list[float]]:
    return {"step": [], "loss": [], "map": [], "precision": [], "recall": []}


def _first_numeric(metrics: dict[str, Any], keys: list[str]) -> float | None:
    for k in keys:
        v = metrics.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def extract_core_metrics(metrics: dict[str, Any]) -> dict[str, float | None]:
    loss = _first_numeric(
        metrics,
        [
            "train/loss",
            "loss",
            "train/box_loss",
            "train/cls_loss",
            "train/dfl_loss",
        ],
    )

    map_val = _first_numeric(
        metrics,
        [
            "metrics/mAP50-95(B)",
            "metrics/mAP50-95",
            "metrics/mAP50(B)",
            "metrics/mAP50",
        ],
    )

    precision = _first_numeric(metrics, ["metrics/precision(B)", "metrics/precision"])
    recall = _first_numeric(metrics, ["metrics/recall(B)", "metrics/recall"])

    return {"loss": loss, "map": map_val, "precision": precision, "recall": recall}


def update_metrics_history(
    history: dict[str, list[float]],
    *,
    step: int,
    metrics: dict[str, Any],
) -> dict[str, list[float]]:
    core = extract_core_metrics(metrics)

    history["step"].append(float(step))
    for k in ["loss", "map", "precision", "recall"]:
        v = core.get(k)
        history[k].append(float(v) if v is not None else math.nan)
    return history


def render_metrics_plot(history: dict[str, list[float]]):  # type: ignore[no-untyped-def]
    import matplotlib.pyplot as plt

    fig, (ax_loss, ax_metrics) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    steps = history.get("step") or []

    def _plot(ax, name: str):  # type: ignore[no-untyped-def]
        ys = history.get(name) or []
        if not steps or not ys:
            return
        ax.plot(steps, ys, label=name)

    _plot(ax_loss, "loss")
    ax_loss.set_ylabel("loss")
    ax_loss.grid(True, alpha=0.3)
    if ax_loss.lines:
        ax_loss.legend(loc="best")

    for name in ["map", "precision", "recall"]:
        _plot(ax_metrics, name)
    ax_metrics.set_ylabel("metrics")
    ax_metrics.set_xlabel("epoch")
    ax_metrics.grid(True, alpha=0.3)
    if ax_metrics.lines:
        ax_metrics.legend(loc="best")

    fig.tight_layout()
    return fig

