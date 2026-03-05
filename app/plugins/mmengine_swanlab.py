from __future__ import annotations

import logging
from typing import Any


logger = logging.getLogger(__name__)


def _flatten_numeric_scalars(data: Any) -> dict[str, float]:
    if not isinstance(data, dict):
        return {}

    out: dict[str, float] = {}
    for k, v in data.items():
        key = str(k)
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out[key] = float(v)
            continue

        if isinstance(v, dict):
            for inner_key in ("value", "val", "mean", "avg", "current"):
                inner = v.get(inner_key)
                if isinstance(inner, bool):
                    continue
                if isinstance(inner, (int, float)):
                    out[key] = float(inner)
                    break

    return out


def _extract_mmengine_metrics(runner: Any) -> dict[str, float]:
    # Prefer the "log buffer" outputs when available.
    buf = getattr(runner, "log_buffer", None)
    output = getattr(buf, "output", None) if buf is not None else None
    metrics = _flatten_numeric_scalars(output)
    if metrics:
        return metrics

    hub = getattr(runner, "message_hub", None)
    get_info = getattr(hub, "get_info", None) if hub is not None else None
    if callable(get_info):
        for key in ("log_scalars", "log_vars", "log_metrics"):
            try:
                info = get_info(key)
            except Exception:
                continue
            metrics = _flatten_numeric_scalars(info)
            if metrics:
                return metrics

    # Last-resort: support test doubles that expose a dict-like "metrics" attribute.
    metrics = _flatten_numeric_scalars(getattr(runner, "metrics", None))
    return metrics


def log_mmengine_epoch_metrics(*, tracker: Any, runner: Any, prefix: str = "") -> None:
    metrics = _extract_mmengine_metrics(runner)
    if not metrics:
        return

    if prefix:
        metrics = {f"{prefix}{k}": v for k, v in metrics.items()}

    step = getattr(runner, "epoch", None)
    try:
        step_i = int(step) if step is not None else None
    except Exception:
        step_i = None

    tracker.log_metrics(metrics, step=step_i)


def ensure_mmengine_swanlab_hook_registered() -> str:
    """
    Register a lightweight MMEngine Hook that forwards epoch-level metrics to a tracker.

    Returns the registered hook type name for use in config dicts (cfg.custom_hooks).
    """

    try:
        from mmengine.hooks import Hook
        from mmengine.registry import HOOKS
    except Exception as e:  # pragma: no cover - optional dependency
        raise ValueError("mmengine is required for MMEngine SwanLab hook") from e

    name = "VisionHubSwanLabHook"
    module_dict = getattr(HOOKS, "module_dict", None) or getattr(HOOKS, "_module_dict", None) or {}
    if isinstance(module_dict, dict) and name in module_dict:
        return name

    @HOOKS.register_module(name=name)  # type: ignore[misc]
    class VisionHubSwanLabHook(Hook):
        def __init__(self, tracker: Any, prefix: str | None = None) -> None:
            self._tracker = tracker
            self._prefix = str(prefix) if prefix else ""

        def after_train_epoch(self, runner) -> None:  # type: ignore[no-untyped-def]
            try:
                log_mmengine_epoch_metrics(tracker=self._tracker, runner=runner, prefix=self._prefix)
            except Exception:
                logger.warning("SwanLab hook failed to log metrics; continuing")

        def after_val_epoch(self, runner) -> None:  # type: ignore[no-untyped-def]
            # Some configs validate every epoch; best-effort forward the same scalar metrics.
            self.after_train_epoch(runner)

    return name
