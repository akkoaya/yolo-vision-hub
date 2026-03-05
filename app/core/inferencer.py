from __future__ import annotations

import io
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from app.core.device import DeviceManager
from app.plugins import PluginNotFoundError, PluginRegistry
from app.utils.visualization import annotate_prediction_on_image


logger = logging.getLogger(__name__)

_SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _require_pil():  # type: ignore[no-untyped-def]
    try:
        from PIL import Image

        return Image
    except Exception as e:  # pragma: no cover - environment dependent
        raise ValueError("Pillow is required for inference. Install optional deps (e.g. yolo26-vision-hub[gradio]).") from e


def _jsonify(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def load_image_bytes(data: bytes):
    Image = _require_pil()
    try:
        img = Image.open(io.BytesIO(data))
        return img.convert("RGB")
    except Exception as e:
        raise ValueError("Invalid image file") from e


def predict_single_image(
    *,
    model: str,
    image,
    device: str = "cpu",
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        plugin = PluginRegistry().get_by_model(model)
    except PluginNotFoundError as e:
        raise ValueError(str(e)) from e

    DeviceManager().select_device(device)

    payload = plugin.predict(model=model, source=image, device=device, params=params or {})
    if not isinstance(payload, list):
        raise ValueError("Plugin predict() must return a list payload")
    if not payload:
        return {"boxes": None, "masks": None, "keypoints": None}
    if not isinstance(payload[0], dict):
        raise ValueError("Plugin predict() payload items must be dict objects")
    return _jsonify(payload[0])


@dataclass(frozen=True)
class BatchInferenceResult:
    input_dir: str
    output_dir: str
    json_path: str
    processed: int


def _iter_image_files(path: Path) -> Iterable[Path]:
    with os.scandir(path) as it:
        for entry in it:
            if not entry.is_file():
                continue
            p = Path(entry.path)
            if p.suffix.lower() not in _SUPPORTED_IMAGE_EXTS:
                continue
            yield p


def run_batch_inference(
    *,
    model: str,
    input_dir: str,
    output_dir: str,
    device: str = "cpu",
    params: dict[str, Any] | None = None,
    save_annotated: bool = True,
    json_filename: str = "predictions.json",
) -> BatchInferenceResult:
    in_dir = Path(input_dir)
    if not in_dir.exists() or not in_dir.is_dir():
        raise ValueError(f"Input directory not found: {input_dir}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / json_filename

    processed = 0
    first = True
    with json_path.open("w", encoding="utf-8") as f:
        f.write("[")

        for img_path in sorted(_iter_image_files(in_dir)):
            img = load_image_bytes(img_path.read_bytes())
            prediction = predict_single_image(model=model, image=img, device=device, params=params)

            if save_annotated:
                annotated = annotate_prediction_on_image(img, prediction)
                annotated.save(out_dir / img_path.name)

            record = {"image": img_path.name, "prediction": prediction}
            if not first:
                f.write(",\n")
            f.write(json.dumps(record, ensure_ascii=False))
            first = False
            processed += 1

        f.write("]\n")

    if processed == 0:
        logger.warning("Batch inference found no images in %s", input_dir)

    return BatchInferenceResult(
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        json_path=str(json_path),
        processed=processed,
    )
