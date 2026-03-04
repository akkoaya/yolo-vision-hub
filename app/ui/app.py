from __future__ import annotations

import gradio as gr

from app.ui.components.model_selector import render_model_selector


def create_gradio_app() -> gr.Blocks:
    theme = gr.themes.Soft()

    with gr.Blocks(title="YOLO26 Vision Hub", theme=theme, analytics_enabled=False) as demo:
        gr.Markdown("# YOLO26 Vision Hub")

        with gr.Tabs():
            with gr.TabItem("Dashboard"):
                gr.Markdown("Dashboard (TBD)")

            with gr.TabItem("Datasets"):
                gr.Markdown("Datasets (TBD)")

            with gr.TabItem("Training"):
                render_model_selector()
                gr.Markdown("Training configuration (TBD)")

            with gr.TabItem("Export"):
                gr.Markdown("Export (TBD)")

            with gr.TabItem("Inference"):
                gr.Markdown("Inference (TBD)")

            with gr.TabItem("Experiments"):
                gr.Markdown("Experiments (TBD)")

    return demo

