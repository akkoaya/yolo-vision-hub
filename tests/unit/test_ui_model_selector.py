from __future__ import annotations

from app.plugins import PluginRegistry
from app.ui.components.model_selector import get_model_choices


def test_model_choices_grouped_by_framework() -> None:
    PluginRegistry().clear()
    choices = get_model_choices()
    assert ("Ultralytics: yolo26n", "yolo26n") in choices
