from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import gradio as gr

from app.utils.dataset_detection import detect_dataset_format, extract_dataset_archive


def _default_output_dir() -> str:
    return str(Path("runs") / "datasets")


def process_dataset_inputs(archive_path: str | None, local_path: str | None, *, output_root: str) -> dict[str, Any]:
    output_root_path = Path(output_root)
    output_root_path.mkdir(parents=True, exist_ok=True)

    dataset_path: str
    if archive_path:
        ts = int(time.time())
        name = Path(archive_path).stem
        out_dir = output_root_path / f"{name}_{ts}"
        dataset_path = extract_dataset_archive(archive_path, output_dir=out_dir)
    elif local_path and local_path.strip():
        dataset_path = local_path.strip()
    else:
        return {"error": "No dataset archive or local path provided"}

    fmt = detect_dataset_format(dataset_path)
    return {"dataset_path": dataset_path, "format": fmt}


def build_dataset_page() -> None:
    gr.Markdown("## Dataset Upload & Format Detection")

    archive = gr.File(
        label="Dataset archive",
        file_types=[".zip", ".tar", ".tar.gz", ".tgz"],
        file_count="single",
        type="filepath",
    )
    local_path = gr.Textbox(label="Local dataset path (optional)")
    output_root = gr.Textbox(label="Extraction root", value=_default_output_dir())
    run = gr.Button("Detect format", variant="primary")

    result = gr.JSON(label="Result")

    def _run(archive_path: str | None, local: str, out_root: str):  # type: ignore[no-untyped-def]
        try:
            return process_dataset_inputs(archive_path, local, output_root=out_root)
        except Exception as e:
            return {"error": str(e), "supported_formats": ["yolo", "coco", "voc"]}

    run.click(_run, inputs=[archive, local_path, output_root], outputs=[result])

