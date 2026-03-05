from __future__ import annotations

import gradio as gr


def build_log_viewer(*, label: str = "Logs", lines: int = 16) -> gr.Textbox:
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
