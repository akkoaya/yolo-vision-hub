from __future__ import annotations

import logging
from importlib.util import find_spec
from typing import Any

from app.core.swanlab_tracker import SwanLabTracker
from app.plugins.base import BaseTrainerPlugin


logger = logging.getLogger(__name__)


_SUPPORTED_MODELS = ["paddleocr"]


class PaddleOCRPlugin(BaseTrainerPlugin):
    def check_dependencies(self) -> tuple[bool, str | None]:
        missing: list[str] = []
        for mod in ("paddleocr", "paddle"):
            if find_spec(mod) is None:
                missing.append(mod)
        if missing:
            return (
                False,
                "Missing dependencies: "
                + ", ".join(missing)
                + ". Try: pip install yolo26-vision-hub[paddleocr] (choose CPU/GPU PaddlePaddle per official docs).",
            )
        return True, None

    def get_supported_models(self) -> list[str]:
        return list(_SUPPORTED_MODELS)

    def get_supported_tasks(self) -> list[str]:
        # OCR includes detection + recognition as a unified task.
        return ["ocr"]

    def get_train_params_schema(self) -> dict[str, Any]:
        # PaddleOCR training is script/config driven; keep parameters minimal.
        return {
            "type": "object",
            "properties": {
                "config_path": {
                    "type": "string",
                    "title": "Config Path",
                    "description": "Path to a PaddleOCR training config (yaml).",
                },
                "work_dir": {
                    "type": "string",
                    "title": "Work Dir",
                    "description": "Output directory for logs/checkpoints.",
                },
                "epochs": {
                    "type": "integer",
                    "title": "Epochs",
                    "description": "Max training epochs (overrides config if supported).",
                    "minimum": 1,
                    "default": 50,
                },
                "lang": {
                    "type": "string",
                    "title": "Language",
                    "description": "OCR language for inference presets (e.g. en, ch, ch_sim).",
                    "default": "en",
                },
            },
            "required": ["config_path"],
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
        # NOTE: PaddleOCR training is typically driven by their tooling (tools/train.py).
        # Keep this plugin as a thin integration layer for now.
        config_path = str((params or {}).get("config_path") or "").strip()
        if not config_path:
            raise ValueError("PaddleOCR requires params.config_path pointing to a training yaml config")

        if tracker is not None:
            try:
                tracker.log_metrics({"paddleocr/started": 1.0}, step=0)
            except Exception:
                pass

        raise ValueError(
            "PaddleOCR training is not implemented in this MVP. "
            "Run PaddleOCR training scripts directly and integrate artifacts back into the hub."
        )

    def get_export_formats(self) -> list[str]:
        return []

    def export(self, **kwargs: Any) -> Any:
        raise ValueError("PaddleOCR export is not implemented (use PaddleOCR tooling)")

    def predict(
        self,
        *,
        model: str,
        source: Any,
        device: str | None = None,
        params: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        # Intentionally not wired into visualization in this MVP.
        raise ValueError("PaddleOCR predict is not implemented in this MVP")
