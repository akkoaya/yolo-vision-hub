from __future__ import annotations

import logging
from typing import Any

from app.core.swanlab_tracker import SwanLabTracker
from app.plugins.base import BaseTrainerPlugin
from app.plugins.registry import PluginRegistry
from app.plugins.ultralytics_plugin.config import MODEL_WEIGHTS


logger = logging.getLogger(__name__)


def add_swanlab_callback(model: Any, tracker: SwanLabTracker) -> None:
    """
    Inject a best-effort SwanLab callback into an Ultralytics model before training.
    """

    def _on_train_epoch_end(trainer) -> None:  # type: ignore[no-untyped-def]
        metrics = getattr(trainer, "metrics", None)
        step = getattr(trainer, "epoch", None)
        if isinstance(metrics, dict):
            tracker.log_metrics(metrics, step=step if isinstance(step, int) else None)

    try:
        model.add_callback("on_train_epoch_end", _on_train_epoch_end)
    except Exception as e:
        logger.warning("Failed to add SwanLab callback: %s", e)


def add_cancel_callback(model: Any, should_cancel) -> None:  # type: ignore[no-untyped-def]
    """
    Inject a cooperative cancellation hook (checked at epoch end).
    """

    def _on_train_epoch_end(trainer) -> None:  # type: ignore[no-untyped-def]
        try:
            if should_cancel():
                setattr(trainer, "stop", True)
        except Exception:
            # Cancellation is best-effort; never crash training loop.
            return

    try:
        model.add_callback("on_train_epoch_end", _on_train_epoch_end)
    except Exception as e:
        logger.warning("Failed to add cancel callback: %s", e)


def _tolist(x: Any) -> Any:
    if x is None:
        return None
    if hasattr(x, "tolist"):
        try:
            return x.tolist()
        except Exception:
            pass
    if hasattr(x, "cpu") and hasattr(x, "numpy"):
        try:
            return x.cpu().numpy().tolist()
        except Exception:
            pass
    return x


def _results_to_payload(results: list[Any]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for r in results:
        boxes = getattr(r, "boxes", None)
        masks = getattr(r, "masks", None)
        keypoints = getattr(r, "keypoints", None)

        boxes_payload = None
        if boxes is not None:
            boxes_payload = {
                "xyxy": _tolist(getattr(boxes, "xyxy", None)),
                "conf": _tolist(getattr(boxes, "conf", None)),
                "cls": _tolist(getattr(boxes, "cls", None)),
            }

        masks_payload = None
        if masks is not None:
            masks_payload = {"xy": _tolist(getattr(masks, "xy", None)), "data": _tolist(getattr(masks, "data", None))}

        keypoints_payload = None
        if keypoints is not None:
            keypoints_payload = {
                "xy": _tolist(getattr(keypoints, "xy", None)),
                "conf": _tolist(getattr(keypoints, "conf", None)),
            }

        payload.append({"boxes": boxes_payload, "masks": masks_payload, "keypoints": keypoints_payload})
    return payload


class UltralyticsPlugin(BaseTrainerPlugin):
    def check_dependencies(self) -> tuple[bool, str | None]:
        try:
            import ultralytics  # noqa: F401

            return True, None
        except Exception:
            return False, "pip install yolo26-vision-hub[ultralytics]"

    def get_supported_models(self) -> list[str]:
        return list(MODEL_WEIGHTS.keys())

    def get_supported_tasks(self) -> list[str]:
        return ["detect", "segment", "classify", "pose", "obb"]

    def get_train_params_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "epochs": {
                    "type": "integer",
                    "title": "Epochs",
                    "description": "Number of training epochs.",
                    "default": 100,
                    "minimum": 1,
                },
                "batch": {
                    "type": "integer",
                    "title": "Batch Size",
                    "description": "Batch size per iteration.",
                    "default": 16,
                    "minimum": 1,
                },
                "imgsz": {
                    "type": "integer",
                    "title": "Image Size",
                    "description": "Input image size (pixels).",
                    "default": 640,
                    "minimum": 32,
                },
                "lr0": {
                    "type": "number",
                    "title": "Initial Learning Rate",
                    "description": "Initial learning rate.",
                    "default": 0.01,
                    "minimum": 0,
                },
                "optimizer": {
                    "type": "string",
                    "title": "Optimizer",
                    "description": "Optimizer type.",
                    "default": "SGD",
                    "enum": ["SGD", "Adam", "AdamW", "RMSProp"],
                },
                "augment": {
                    "type": "boolean",
                    "title": "Augment",
                    "description": "Enable data augmentation.",
                    "default": True,
                },
                "hsv_h": {
                    "type": "number",
                    "title": "HSV-H",
                    "description": "HSV hue augmentation fraction.",
                    "default": 0.015,
                    "minimum": 0,
                    "maximum": 1,
                },
                "hsv_s": {
                    "type": "number",
                    "title": "HSV-S",
                    "description": "HSV saturation augmentation fraction.",
                    "default": 0.7,
                    "minimum": 0,
                    "maximum": 1,
                },
                "hsv_v": {
                    "type": "number",
                    "title": "HSV-V",
                    "description": "HSV value augmentation fraction.",
                    "default": 0.4,
                    "minimum": 0,
                    "maximum": 1,
                },
                "degrees": {
                    "type": "number",
                    "title": "Degrees",
                    "description": "Rotation degrees (+/-).",
                    "default": 0.0,
                    "minimum": 0,
                },
                "translate": {
                    "type": "number",
                    "title": "Translate",
                    "description": "Translation fraction.",
                    "default": 0.1,
                    "minimum": 0,
                    "maximum": 1,
                },
                "scale": {
                    "type": "number",
                    "title": "Scale",
                    "description": "Scale gain.",
                    "default": 0.5,
                    "minimum": 0,
                },
                "fliplr": {
                    "type": "number",
                    "title": "Flip LR",
                    "description": "Left-right flip probability.",
                    "default": 0.5,
                    "minimum": 0,
                    "maximum": 1,
                },
                "mosaic": {
                    "type": "number",
                    "title": "Mosaic",
                    "description": "Mosaic augmentation probability.",
                    "default": 1.0,
                    "minimum": 0,
                    "maximum": 1,
                },
            },
            "required": ["epochs", "batch", "imgsz"],
            "additionalProperties": True,
        }

    def train(
        self,
        *,
        model: str,
        data: str,
        task: str | None = None,
        device: str = "cpu",
        params: dict[str, Any] | None = None,
        tracker: SwanLabTracker | None = None,
        resume: bool = False,
        checkpoint_path: str | None = None,
        cancel_check=None,  # type: ignore[no-untyped-def]
        **kwargs: Any,
    ) -> Any:
        from ultralytics import YOLO

        weights: str
        if resume and checkpoint_path:
            weights = checkpoint_path
        else:
            if model not in MODEL_WEIGHTS:
                raise ValueError(f"Unsupported model '{model}'")
            weights = MODEL_WEIGHTS[model]

        yolo = YOLO(weights, task=task)

        if tracker is not None:
            add_swanlab_callback(yolo, tracker)

        if cancel_check is not None:
            add_cancel_callback(yolo, cancel_check)

        try:
            train_kwargs = {**(params or {}), **kwargs, "data": data, "device": device, "resume": bool(resume)}
            return yolo.train(**train_kwargs)
        finally:
            if tracker is not None:
                tracker.finish()

    def get_export_formats(self) -> list[str]:
        try:
            from ultralytics.engine.exporter import export_formats

            fmts = export_formats()
            return [*list(fmts["Argument"][1:])]
        except Exception:
            return []

    def export(
        self,
        *,
        model: str,
        format: str,
        params: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str:
        from ultralytics import YOLO

        if model not in MODEL_WEIGHTS:
            raise ValueError(f"Unsupported model '{model}'")

        weights = MODEL_WEIGHTS[model]
        yolo = YOLO(weights)
        export_kwargs = {**(params or {}), **kwargs, "format": format}
        return str(yolo.export(**export_kwargs))

    def predict(
        self,
        *,
        model: str,
        source: Any,
        device: str | None = None,
        params: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        from ultralytics import YOLO

        if model not in MODEL_WEIGHTS:
            raise ValueError(f"Unsupported model '{model}'")

        weights = MODEL_WEIGHTS[model]
        yolo = YOLO(weights)
        predict_kwargs = {**(params or {}), **kwargs}
        if device is not None:
            predict_kwargs["device"] = device

        results = yolo.predict(source=source, **predict_kwargs)
        return _results_to_payload(list(results))


# Register on import (dependency self-check may skip).
try:
    PluginRegistry().register(UltralyticsPlugin())
except Exception:
    # Avoid import-time crashes; registry/register is best-effort.
    logger.exception("Failed to register UltralyticsPlugin")
