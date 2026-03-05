from __future__ import annotations

import logging
from importlib.util import find_spec
from typing import Any

from app.core.swanlab_tracker import SwanLabTracker
from app.plugins.mmengine_swanlab import ensure_mmengine_swanlab_hook_registered
from app.plugins.base import BaseTrainerPlugin


logger = logging.getLogger(__name__)


_SUPPORTED_MODELS = ["mmdet_faster_rcnn", "mmdet_ssd", "mmdet_fcos"]
_CONFIG_HINTS: dict[str, str] = {
    "mmdet_faster_rcnn": "configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py",
    "mmdet_ssd": "configs/ssd/ssd300_coco.py",
    "mmdet_fcos": "configs/fcos/fcos_r50_caffe_fpn_gn-head_1x_coco.py",
}


class MMDetPlugin(BaseTrainerPlugin):
    def check_dependencies(self) -> tuple[bool, str | None]:
        missing: list[str] = []
        for mod in ("mmdet", "mmengine"):
            if find_spec(mod) is None:
                missing.append(mod)
        if missing:
            return (
                False,
                "Missing dependencies: "
                + ", ".join(missing)
                + ". Try: pip install yolo26-vision-hub[mmdet] (may require mmcv / CUDA wheels).",
            )
        return True, None

    def get_supported_models(self) -> list[str]:
        return list(_SUPPORTED_MODELS)

    def get_supported_tasks(self) -> list[str]:
        return ["detect"]

    def get_train_params_schema(self) -> dict[str, Any]:
        # MMDetection is config-driven; keep schema minimal but UI-friendly.
        return {
            "type": "object",
            "properties": {
                "config_path": {
                    "type": "string",
                    "title": "Config Path",
                    "description": "Path to an MMDetection config .py file (hint: "
                    + _CONFIG_HINTS.get(_SUPPORTED_MODELS[0], "configs/...")  # type: ignore[index]
                    + ").",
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
                    "default": 12,
                },
                "batch": {
                    "type": "integer",
                    "title": "Batch Size",
                    "description": "Batch size (overrides config if supported).",
                    "minimum": 1,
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
        """
        Best-effort training entrypoint.

        This implementation expects a full MMDetection config via `params["config_path"]`.
        """

        config_path = str((params or {}).get("config_path") or "").strip()
        if not config_path:
            raise ValueError("MMDetection requires params.config_path pointing to a valid config file")

        try:
            from mmengine.config import Config
            from mmengine.runner import Runner
        except Exception as e:
            raise ValueError("MMDetection dependencies not available") from e

        cfg = Config.fromfile(config_path)
        if (params or {}).get("work_dir"):
            cfg.work_dir = str((params or {})["work_dir"])

        # Best-effort overrides; config may ignore.
        if (params or {}).get("epochs") is not None:
            try:
                cfg.train_cfg.max_epochs = int((params or {})["epochs"])
            except Exception:
                pass
        if resume:
            cfg.resume = True

        if checkpoint_path:
            cfg.load_from = str(checkpoint_path)

        if tracker is not None:
            try:
                hook_name = ensure_mmengine_swanlab_hook_registered()
                cfg.custom_hooks = list(getattr(cfg, "custom_hooks", []) or [])
                cfg.custom_hooks.append({"type": hook_name, "tracker": tracker, "prefix": "mmdet/"})
            except Exception:
                logger.warning("Failed to attach SwanLab hook to MMDet config; continuing")

        runner = Runner.from_cfg(cfg)
        try:
            return runner.train()
        finally:
            if tracker is not None:
                tracker.finish()

    def get_export_formats(self) -> list[str]:
        return []

    def export(self, **kwargs: Any) -> Any:
        raise ValueError("MMDetection export is not implemented (use MMDet tooling)")

    def predict(self, **kwargs: Any) -> Any:
        raise ValueError("MMDetection predict is not implemented (use MMDet inferencer tooling)")
