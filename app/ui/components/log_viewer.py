from __future__ import annotations

import gradio as gr
from gradio.i18n import I18nData

from app.ui.gradio_i18n import t


def build_log_viewer(*, label: str | I18nData = t("Logs"), lines: int = 16) -> gr.Textbox:
    textbox_kwargs = {
        "label": label,
        "lines": lines,
        "max_lines": lines,
        "interactive": False,
        "autoscroll": True,
    }
    try:
        return gr.Textbox(**textbox_kwargs, show_copy_button=True)
    except TypeError:
        return gr.Textbox(**textbox_kwargs)
