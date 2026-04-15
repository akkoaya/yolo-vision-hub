from __future__ import annotations

import pytest
import logging

from app.plugins import BaseTrainerPlugin, PluginNotFoundError, PluginRegistry


class _DummyPlugin(BaseTrainerPlugin):
    def get_supported_models(self) -> list[str]:
        return ["yolo26n"]

    def get_supported_tasks(self) -> list[str]:
        return ["detect"]

    def get_train_params_schema(self) -> dict:
        return {"type": "object", "properties": {}}

    def train(self, **kwargs):  # type: ignore[no-untyped-def]
        return {"ok": True}

    def get_export_formats(self) -> list[str]:
        return ["onnx"]

    def export(self, **kwargs):  # type: ignore[no-untyped-def]
        return "model.onnx"

    def predict(self, **kwargs):  # type: ignore[no-untyped-def]
        return []


def test_plugin_registry_register_and_lookup() -> None:
    registry = PluginRegistry()
    registry.clear()

    plugin = _DummyPlugin()
    registry.register(plugin)

    assert PluginRegistry() is registry  # singleton
    assert registry.get_by_model("yolo26n") is plugin
    assert registry.get_by_task("detect") == [plugin]
    assert registry.list_all() == [plugin]


def test_plugin_registry_unknown_model_raises() -> None:
    registry = PluginRegistry()
    registry.clear()

    with pytest.raises(PluginNotFoundError):
        registry.get_by_model("unknown")


def test_abc_enforced_at_instantiation() -> None:
    class _BadPlugin(BaseTrainerPlugin):
        def get_supported_models(self) -> list[str]:
            return []

        def get_supported_tasks(self) -> list[str]:
            return []

        def get_train_params_schema(self) -> dict:
            return {}

        def train(self, **kwargs):  # type: ignore[no-untyped-def]
            return None

        def get_export_formats(self) -> list[str]:
            return []

        def export(self, **kwargs):  # type: ignore[no-untyped-def]
            return None

        # predict() intentionally missing

    with pytest.raises(TypeError):
        _BadPlugin()


def test_dependency_self_check_skips_plugin(caplog) -> None:
    class _MissingDepsPlugin(_DummyPlugin):
        def get_supported_models(self) -> list[str]:
            return ["missingdeps-model"]

        def check_dependencies(self) -> tuple[bool, str | None]:
            return False, "pip install yolo26-vision-hub[ultralytics]"

    registry = PluginRegistry()
    registry.clear()

    with caplog.at_level(logging.WARNING):
        registry.register(_MissingDepsPlugin())
        registry.register(_DummyPlugin())

    assert "Skipping plugin" in caplog.text
    assert "pip install yolo26-vision-hub[ultralytics]" in caplog.text
    assert registry.get_by_model("yolo26n").__class__ is _DummyPlugin
    with pytest.raises(PluginNotFoundError):
        registry.get_by_model("missingdeps-model")


def test_get_by_model_discovers_plugins_when_registry_is_empty(monkeypatch) -> None:
    import app.plugins.discovery as discovery_mod

    registry = PluginRegistry()
    registry.clear()

    calls = {"count": 0}

    def _fake_discover() -> None:
        calls["count"] += 1
        registry.register(_DummyPlugin())

    monkeypatch.setattr(discovery_mod, "discover_plugins", _fake_discover)

    plugin = registry.get_by_model("yolo26n")

    assert plugin.__class__ is _DummyPlugin
    assert calls["count"] == 1
