from __future__ import annotations

from typing import Any

from app.plugins.base import BaseTrainerPlugin
from app.plugins.ultralytics_plugin.config import MODEL_WEIGHTS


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

    def train(self, **kwargs: Any) -> Any:
        raise NotImplementedError("UltralyticsPlugin.train is implemented in PH07-02")

    def get_export_formats(self) -> list[str]:
        return []

    def export(self, **kwargs: Any) -> Any:
        raise NotImplementedError("UltralyticsPlugin.export is implemented in PH07-02")

    def predict(self, **kwargs: Any) -> Any:
        raise NotImplementedError("UltralyticsPlugin.predict is implemented in PH07-02")

