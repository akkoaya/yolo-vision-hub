from __future__ import annotations

import pandas as pd

from app.ui.pages.experiments import _config_diffs, _core_metrics_table, _parse_experiment_ids


def test_parse_experiment_ids_dedupes_and_ignores_invalid() -> None:
    assert _parse_experiment_ids("1, 2, x, 2, -3, 0, 5") == [1, 2, 5]


def test_core_metrics_table_handles_different_metric_sets() -> None:
    experiments = [
        {
            "experiment_id": 1,
            "metrics": {"metrics/mAP50-95(B)": 0.5, "metrics/precision(B)": 0.9},
        },
        {
            "experiment_id": 2,
            "metrics": {"metrics/mAP50": 0.6, "metrics/recall": 0.8, "train/loss": 1.2},
        },
    ]
    df = _core_metrics_table(experiments)
    assert set(df["metric"]) == {"loss", "map", "precision", "recall"}

    row_map = df[df["metric"] == "map"].iloc[0]
    assert float(row_map["1"]) == 0.5
    assert float(row_map["2"]) == 0.6

    row_loss = df[df["metric"] == "loss"].iloc[0]
    assert pd.isna(row_loss["1"])
    assert float(row_loss["2"]) == 1.2


def test_config_diffs_highlights_changes() -> None:
    diffs = _config_diffs(
        [
            {"experiment_id": 1, "config": {"a": 1, "b": 2}},
            {"experiment_id": 2, "config": {"a": 2, "b": 2}},
        ]
    )
    assert "exp_1.config" in diffs
    assert "exp_2.config" in diffs
    assert "-  \"a\": 1" in diffs
    assert "+  \"a\": 2" in diffs

