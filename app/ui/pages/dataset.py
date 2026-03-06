from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import gradio as gr

from app.ui.gradio_i18n import t, ts
from app.utils.dataset_detection import detect_dataset_format, extract_dataset_archive
from app.utils.dataset_ops import (
    class_distribution_plot,
    compute_dataset_stats,
    convert_coco_to_yolo,
    convert_voc_to_yolo,
    convert_yolo_to_coco,
    list_dataset_versions,
    preview_dataset_page,
    record_dataset_version,
)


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
    gr.Markdown(t("## Dataset Upload & Format Detection"))

    archive = gr.File(
        label=t("Dataset archive"),
        file_types=[".zip", ".tar", ".tar.gz", ".tgz"],
        file_count="single",
        type="filepath",
    )
    local_path = gr.Textbox(label=t("Local dataset path (optional)"))
    output_root = gr.Textbox(label=t("Extraction root"), value=_default_output_dir())
    run = gr.Button(t("Detect format"), variant="primary")

    dataset_dir = gr.Textbox(label=t("Dataset directory"), interactive=True)
    detected_format = gr.Textbox(label=t("Detected format"), interactive=False)
    result = gr.JSON(label=t("Result"))

    def _run(archive_path: str | None, local: str, out_root: str):  # type: ignore[no-untyped-def]
        try:
            res = process_dataset_inputs(archive_path, local, output_root=out_root)
            if "error" not in res and res.get("dataset_path"):
                record_dataset_version(
                    res["dataset_path"],
                    action="detect",
                    details={"format": res.get("format"), "source": archive_path or local},
                )
            return res, res.get("dataset_path") or "", res.get("format") or ""
        except Exception as e:
            err = {"error": str(e), "supported_formats": ["yolo", "coco", "voc"]}
            return err, "", ""

    run.click(_run, inputs=[archive, local_path, output_root], outputs=[result, dataset_dir, detected_format])

    with gr.Tabs():
        with gr.TabItem(t("Preview")):
            with gr.Row():
                page = gr.Number(label=t("Page"), precision=0, value=1)
                page_size = gr.Number(label=t("Page size"), precision=0, value=8)
                refresh_preview = gr.Button(t("Load preview"), variant="primary")
            preview_err = gr.Textbox(label=t("Error"), interactive=False)
            preview_info = gr.JSON(label=t("Info"))
            gallery = gr.Gallery(label=t("Images"), columns=4, height=320)

            def _preview(path: str, fmt: str, page_val: float, size_val: float):  # type: ignore[no-untyped-def]
                if not path.strip():
                    return [], {}, ts("Dataset directory not set")
                try:
                    fmt_val = fmt.strip() or detect_dataset_format(path)
                    imgs, info = preview_dataset_page(path, fmt=fmt_val, page=int(page_val), page_size=int(size_val))
                    return imgs, info, ""
                except Exception as e:
                    return [], {}, str(e)

            refresh_preview.click(
                _preview,
                inputs=[dataset_dir, detected_format, page, page_size],
                outputs=[gallery, preview_info, preview_err],
            )

        with gr.TabItem(t("Stats")):
            refresh_stats = gr.Button(t("Compute stats"), variant="primary")
            stats_err = gr.Textbox(label=t("Error"), interactive=False)
            stats_plot = gr.Plot(label=t("Class distribution"))
            stats_json = gr.JSON(label=t("Stats"))

            def _stats(path: str, fmt: str):  # type: ignore[no-untyped-def]
                if not path.strip():
                    return None, {}, ts("Dataset directory not set")
                try:
                    fmt_val = fmt.strip() or detect_dataset_format(path)
                    stats = compute_dataset_stats(path, fmt=fmt_val)
                    fig = class_distribution_plot(stats.get("class_distribution") or {})
                    return fig, stats, ""
                except Exception as e:
                    return None, {}, str(e)

            refresh_stats.click(_stats, inputs=[dataset_dir, detected_format], outputs=[stats_plot, stats_json, stats_err])

        with gr.TabItem(t("Convert")):
            gr.Markdown(t("Supported: COCO → YOLO, YOLO → COCO, VOC → YOLO (outputs a new dataset directory)"))
            convert_output_root = gr.Textbox(label=t("Output root"), value=str(Path("runs") / "dataset_conversions"))
            target_format = gr.Dropdown(label=t("Target format"), choices=["yolo", "coco"], value="yolo")
            convert_btn = gr.Button(t("Convert"), variant="primary")
            convert_result = gr.JSON(label=t("Conversion result"))

            def _convert(path: str, fmt: str, target: str, out_root: str):  # type: ignore[no-untyped-def]
                if not path.strip():
                    return {"error": "Dataset directory not set"}, path, fmt
                try:
                    fmt_val = fmt.strip() or detect_dataset_format(path)
                    target_val = target.strip() or "yolo"
                    out_root_path = Path(out_root)
                    out_root_path.mkdir(parents=True, exist_ok=True)

                    out_dir: Path
                    if fmt_val == "coco" and target_val == "yolo":
                        out_dir = out_root_path / f"coco_to_yolo_{int(time.time())}"
                        res = convert_coco_to_yolo(path, output_dir=out_dir)
                    elif fmt_val == "yolo" and target_val == "coco":
                        out_dir = out_root_path / f"yolo_to_coco_{int(time.time())}"
                        res = convert_yolo_to_coco(path, output_dir=out_dir)
                    elif fmt_val == "voc" and target_val == "yolo":
                        out_dir = out_root_path / f"voc_to_yolo_{int(time.time())}"
                        res = convert_voc_to_yolo(path, output_dir=out_dir)
                    else:
                        return {"error": f"Unsupported conversion: {fmt_val} → {target_val}"}, path, fmt_val

                    # Switch to converted dataset for preview/stats/versions.
                    return res, str(out_dir), target_val
                except Exception as e:
                    return {"error": str(e)}, path, fmt

            convert_btn.click(
                _convert,
                inputs=[dataset_dir, detected_format, target_format, convert_output_root],
                outputs=[convert_result, dataset_dir, detected_format],
            )

        with gr.TabItem(t("Versions")):
            refresh_versions = gr.Button(t("Refresh versions"), variant="primary")
            versions = gr.JSON(label=t("Version history"))

            def _versions(path: str):  # type: ignore[no-untyped-def]
                if not path.strip():
                    return []
                return list_dataset_versions(path)

            refresh_versions.click(_versions, inputs=[dataset_dir], outputs=[versions])
