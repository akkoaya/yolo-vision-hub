from __future__ import annotations

import gradio as gr


def build_log_viewer(*, label: str = "Logs", lines: int = 16) -> gr.Textbox:
    return gr.Textbox(
        label=label,
        lines=lines,
        max_lines=lines,
        interactive=False,
        autoscroll=True,
        show_copy_button=True,
    )

