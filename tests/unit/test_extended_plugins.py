from __future__ import annotations

import logging

import pytest

from app.plugins import PluginNotFoundError, PluginRegistry
from app.plugins.discovery import discover_plugins


def test_optional_plugins_skip_when_deps_missing(monkeypatch, caplog) -> None:
    import app.plugins.mmdet_plugin as mmdet_mod
    import app.plugins.mmseg_plugin as mmseg_mod
    import app.plugins.paddleocr_plugin as ocr_mod

    # Force all optional dependencies to look missing regardless of environment.
    monkeypatch.setattr(mmdet_mod, "find_spec", lambda _name: None)
    monkeypatch.setattr(mmseg_mod, "find_spec", lambda _name: None)
    monkeypatch.setattr(ocr_mod, "find_spec", lambda _name: None)

    registry = PluginRegistry()
    registry.clear()

    with caplog.at_level(logging.WARNING):
        discover_plugins()

    # Ultralytics remains usable.
    assert registry.get_by_model("yolo26n").__class__.__name__ == "UltralyticsPlugin"

    # Optional plugins should be skipped, not crash the registry.
    with pytest.raises(PluginNotFoundError):
        registry.get_by_model("mmdet_faster_rcnn")
    with pytest.raises(PluginNotFoundError):
        registry.get_by_model("mmseg_deeplabv3p")
    with pytest.raises(PluginNotFoundError):
        registry.get_by_model("paddleocr")

    assert "Skipping plugin" in caplog.text


def test_optional_plugins_register_when_deps_present(monkeypatch) -> None:
    import app.plugins.mmdet_plugin as mmdet_mod
    import app.plugins.mmseg_plugin as mmseg_mod
    import app.plugins.paddleocr_plugin as ocr_mod

    monkeypatch.setattr(mmdet_mod, "find_spec", lambda _name: object())
    monkeypatch.setattr(mmseg_mod, "find_spec", lambda _name: object())
    monkeypatch.setattr(ocr_mod, "find_spec", lambda _name: object())

    from app.plugins.mmdet_plugin import MMDetPlugin
    from app.plugins.mmseg_plugin import MMSegPlugin
    from app.plugins.paddleocr_plugin import PaddleOCRPlugin

    registry = PluginRegistry()
    registry.clear()

    registry.register(MMDetPlugin())
    registry.register(MMSegPlugin())
    registry.register(PaddleOCRPlugin())

    assert registry.get_by_model("mmdet_faster_rcnn").__class__ is MMDetPlugin
    assert registry.get_by_model("mmseg_deeplabv3p").__class__ is MMSegPlugin
    assert registry.get_by_model("paddleocr").__class__ is PaddleOCRPlugin

