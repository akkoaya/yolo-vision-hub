from __future__ import annotations

from app.plugins.ultralytics_plugin import UltralyticsPlugin


def test_supported_models_and_tasks() -> None:
    plugin = UltralyticsPlugin()
    models = plugin.get_supported_models()
    assert "yolo26n" in models
    assert len(models) == len(set(models))  # uniqueness
    assert plugin.get_supported_tasks() == ["detect", "segment", "classify", "pose", "obb"]


def test_train_params_schema_contains_core_fields() -> None:
    plugin = UltralyticsPlugin()
    schema = plugin.get_train_params_schema()
    props = schema["properties"]
    for field in ["epochs", "batch", "imgsz", "lr0", "optimizer", "augment"]:
        assert field in props
    assert props["epochs"]["type"] == "integer"
    assert props["epochs"]["default"] >= 1

