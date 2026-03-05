from __future__ import annotations

from types import SimpleNamespace

from app.plugins.mmengine_swanlab import log_mmengine_epoch_metrics


def test_log_mmengine_epoch_metrics_forwards_numeric_scalars() -> None:
    logged: dict[str, object] = {}

    class _Tracker:
        def log_metrics(self, metrics, *, step=None):  # type: ignore[no-untyped-def]
            logged["metrics"] = dict(metrics)
            logged["step"] = step

    runner = SimpleNamespace(
        epoch=3,
        metrics={
            "loss": {"value": 1.25},
            "precision": 0.9,
            "non_numeric": "x",
        },
    )

    log_mmengine_epoch_metrics(tracker=_Tracker(), runner=runner, prefix="mmdet/")

    assert logged["step"] == 3
    assert logged["metrics"]["mmdet/loss"] == 1.25
    assert logged["metrics"]["mmdet/precision"] == 0.9

