from __future__ import annotations

import gradio as gr

from app.ui.gradio_i18n import t
from app.ui.pages.export import build_export_page
from app.ui.pages.experiments import build_experiments_page
from app.ui.pages.inference import build_inference_page
from app.ui.pages.dashboard import build_dashboard_page
from app.ui.pages.dataset import build_dataset_page
from app.ui.pages.training import build_training_page
from app.ui.pages.training_monitor import build_training_monitor_page


def create_gradio_app() -> gr.Blocks:
    theme = gr.themes.Soft()

    with gr.Blocks(title=t("YOLO26 Vision Hub"), theme=theme, analytics_enabled=False) as demo:
        gr.Markdown(t("# YOLO26 Vision Hub"))

        with gr.Tabs():
            with gr.TabItem(t("Dashboard")):
                build_dashboard_page()

            with gr.TabItem(t("Datasets")):
                build_dataset_page()

            with gr.TabItem(t("Training")):
                with gr.Tabs():
                    with gr.TabItem(t("Configuration")):
                        build_training_page()

                    with gr.TabItem(t("Monitor")):
                        build_training_monitor_page()

            with gr.TabItem(t("Export")):
                build_export_page()

            with gr.TabItem(t("Inference")):
                build_inference_page()

            with gr.TabItem(t("Experiments")):
                build_experiments_page()

    return demo
