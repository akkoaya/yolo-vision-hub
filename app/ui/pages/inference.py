from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

import gradio as gr

from app.core.device import DeviceManager
from app.core.inferencer import predict_single_image
from app.ui.components.model_selector import render_model_selector
from app.ui.gradio_i18n import localize_headers, t, ts
from app.utils.visualization import annotate_prediction_on_image


_SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _device_choices() -> list[str]:
    return [d.id for d in DeviceManager().get_available_devices()]


def prediction_to_table_rows(prediction: dict[str, Any]) -> list[list[Any]]:
    boxes = (prediction or {}).get("boxes") or {}
    xyxy = boxes.get("xyxy") or []
    conf = boxes.get("conf") or []
    cls = boxes.get("cls") or []

    rows: list[list[Any]] = []
    if not isinstance(xyxy, list):
        return rows

    for idx, box in enumerate(xyxy):
        if not (isinstance(box, list) and len(box) >= 4):
            continue
        rows.append(
            [
                idx,
                cls[idx] if idx < len(cls) else None,
                conf[idx] if idx < len(conf) else None,
                box[0],
                box[1],
                box[2],
                box[3],
            ]
        )
    return rows


def _iter_image_paths(input_dir: str) -> Iterable[Path]:
    in_dir = Path(input_dir)
    with os.scandir(in_dir) as it:
        for entry in it:
            if not entry.is_file():
                continue
            p = Path(entry.path)
            if p.suffix.lower() not in _SUPPORTED_IMAGE_EXTS:
                continue
            yield p


def run_image_inference(*, model: str, device: str, image) -> tuple[Any, list[list[Any]], dict[str, Any]]:
    prediction = predict_single_image(model=model, image=image, device=device)
    annotated = annotate_prediction_on_image(image, prediction)
    rows = prediction_to_table_rows(prediction)
    return annotated, rows, prediction


def run_video_inference(*, model: str, device: str, video_path: str) -> str:
    try:
        import cv2  # type: ignore
    except Exception as e:  # pragma: no cover - environment dependent
        raise ValueError("OpenCV is required for video inference") from e

    try:
        from PIL import Image
    except Exception as e:  # pragma: no cover - environment dependent
        raise ValueError("Pillow is required for video inference") from e

    try:
        import numpy as np
    except Exception as e:  # pragma: no cover - environment dependent
        raise ValueError("NumPy is required for video inference") from e

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Failed to open video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid video dimensions")

    out_dir = Path("runs") / "inference"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (Path(video_path).stem + "_annotated.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        cap.release()
        raise ValueError("Failed to create output video writer")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            prediction = predict_single_image(model=model, image=pil, device=device)
            annotated = annotate_prediction_on_image(pil, prediction)
            annotated_bgr = cv2.cvtColor(np.asarray(annotated), cv2.COLOR_RGB2BGR)
            writer.write(annotated_bgr)
    finally:
        cap.release()
        writer.release()

    return str(out_path)


def stream_batch_inference(
    *,
    model: str,
    device: str,
    input_dir: str,
    output_dir: str,
) -> Iterable[tuple[int, list[str], str, str]]:
    in_dir = Path(input_dir)
    if not in_dir.exists() or not in_dir.is_dir():
        yield 0, [], "Input directory not found", ""
        return

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "predictions.json"

    images = sorted(list(_iter_image_paths(str(in_dir))))
    total = len(images)
    if total == 0:
        yield 0, [], "No images found", str(json_path)
        json_path.write_text("[]\n", encoding="utf-8")
        return

    gallery: list[str] = []
    processed = 0
    with json_path.open("w", encoding="utf-8") as f:
        f.write("[")
        for idx, img_path in enumerate(images):
            from app.core.inferencer import load_image_bytes

            img = load_image_bytes(img_path.read_bytes())
            prediction = predict_single_image(model=model, image=img, device=device)
            annotated = annotate_prediction_on_image(img, prediction)
            out_img_path = out_dir / img_path.name
            annotated.save(out_img_path)
            gallery.append(str(out_img_path))

            record = {"image": img_path.name, "prediction": prediction}
            if idx > 0:
                f.write(",\n")
            f.write(json.dumps(record, ensure_ascii=False))

            processed += 1
            progress = int(processed * 100 / total) if total else 0
            if processed == total or processed % 5 == 0:
                yield progress, list(gallery), f"Processed {processed}/{total}", str(json_path)

        f.write("]\n")

    yield 100, list(gallery), "completed", str(json_path)


def build_inference_page() -> None:
    model = render_model_selector(label=t("Model"))
    device = gr.Dropdown(label=t("Device"), choices=_device_choices(), value="cpu")

    with gr.Tabs():
        with gr.TabItem(t("Image")):
            image_in = gr.Image(label=t("Image"), type="pil")
            run = gr.Button(t("Run Inference"), variant="primary")
            error = gr.Textbox(label=t("Error"), interactive=False)

            annotated_out = gr.Image(label=t("Annotated"), type="pil")
            pred_json = gr.JSON(label=t("Prediction"))
            pred_table = gr.Dataframe(
                headers=localize_headers(["idx", "cls", "conf", "x1", "y1", "x2", "y2"]),
                datatype=["number", "str", "number", "number", "number", "number", "number"],
                row_count=(0, "dynamic"),
                col_count=(7, "fixed"),
                interactive=False,
                wrap=True,
            )

            def _run_image(m: str, d: str, img):  # type: ignore[no-untyped-def]
                if img is None:
                    return None, {}, [], ts("No image provided")
                try:
                    annotated, rows, pred = run_image_inference(model=m, device=d, image=img)
                except Exception as e:
                    return None, {}, [], str(e)
                return annotated, pred, rows, ""

            run.click(
                _run_image,
                inputs=[model, device, image_in],
                outputs=[annotated_out, pred_json, pred_table, error],
            )

        with gr.TabItem(t("Video")):
            video_in = gr.Video(label=t("Video"))
            run_video = gr.Button(t("Run Video Inference"), variant="primary")
            video_err = gr.Textbox(label=t("Error"), interactive=False)
            video_out = gr.Video(label=t("Annotated video"))

            def _run_video(m: str, d: str, v):  # type: ignore[no-untyped-def]
                if not v:
                    return None, ts("No video provided")
                try:
                    return run_video_inference(model=m, device=d, video_path=str(v)), ""
                except Exception as e:
                    return None, str(e)

            run_video.click(_run_video, inputs=[model, device, video_in], outputs=[video_out, video_err])

        with gr.TabItem(t("Batch")):
            in_dir = gr.Textbox(label=t("Input folder"), placeholder=t("Path to image folder"))
            out_dir = gr.Textbox(label=t("Output folder"), value=str(Path("runs") / "batch_inference"))
            run_batch = gr.Button(t("Run Batch Inference"), variant="primary")
            progress = gr.Slider(label=t("Progress"), minimum=0, maximum=100, value=0, interactive=False)
            info = gr.Textbox(label=t("Info"), interactive=False)
            json_out = gr.Textbox(label="predictions.json", interactive=False)
            gallery = gr.Gallery(label=t("Results"), columns=4, height=300)

            def _run_batch(m: str, d: str, input_dir: str, output_dir: str):  # type: ignore[no-untyped-def]
                yield 0, [], ts("starting"), ""
                try:
                    for p, g, msg, jp in stream_batch_inference(
                        model=m,
                        device=d,
                        input_dir=input_dir,
                        output_dir=output_dir,
                    ):
                        yield p, g, msg, jp
                except Exception as e:
                    yield 0, [], str(e), ""

            run_batch.click(_run_batch, inputs=[model, device, in_dir, out_dir], outputs=[progress, gallery, info, json_out])
