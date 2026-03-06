from __future__ import annotations

import gradio as gr
from gradio.i18n import I18nData

from app.plugins.discovery import discover_plugins
from app.plugins.registry import PluginRegistry
from app.ui.gradio_i18n import t


def get_model_choices() -> list[tuple[str, str]]:
    discover_plugins()

    registry = PluginRegistry()
    grouped: dict[str, list[str]] = {}
    for plugin in registry.list_all():
        framework = plugin.__class__.__name__
        if framework.endswith("Plugin"):
            framework = framework[: -len("Plugin")]
        grouped.setdefault(framework, []).extend(plugin.get_supported_models())

    choices: list[tuple[str, str]] = []
    for framework in sorted(grouped):
        for model in sorted(set(grouped[framework])):
            choices.append((f"{framework}: {model}", model))
    return choices


def render_model_selector(*, label: str | I18nData = t("Model"), value: str | None = None) -> gr.Dropdown:
    return gr.Dropdown(
        label=label,
        choices=get_model_choices(),
        value=value,
        type="value",
        filterable=True,
    )
