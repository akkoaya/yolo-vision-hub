from __future__ import annotations

import gradio as gr

from app.ui.pages.export import build_export_page
from app.ui.pages.experiments import build_experiments_page
from app.ui.pages.inference import build_inference_page
from app.ui.pages.dashboard import build_dashboard_page
from app.ui.pages.dataset import build_dataset_page
from app.ui.pages.training import build_training_page
from app.ui.pages.training_monitor import build_training_monitor_page


def create_gradio_app() -> gr.Blocks:
    theme = gr.themes.Soft()

    with gr.Blocks(title="YOLO26 Vision Hub", theme=theme, analytics_enabled=False) as demo:
        gr.Markdown("# YOLO26 Vision Hub")

        with gr.Tabs():
            with gr.TabItem("Dashboard"):
                build_dashboard_page()

            with gr.TabItem("Datasets"):
                build_dataset_page()

            with gr.TabItem("Training"):
                with gr.Tabs():
                    with gr.TabItem("Configuration"):
                        build_training_page()

                    with gr.TabItem("Monitor"):
                        build_training_monitor_page()

            with gr.TabItem("Export"):
                build_export_page()

            with gr.TabItem("Inference"):
                build_inference_page()

            with gr.TabItem("Experiments"):
                build_experiments_page()

    return demo
