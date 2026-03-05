from __future__ import annotations

import logging
from importlib.util import find_spec
from typing import Any

from app.core.swanlab_tracker import SwanLabTracker
from app.plugins.base import BaseTrainerPlugin
from app.plugins.mmengine_swanlab import ensure_mmengine_swanlab_hook_registered


logger = logging.getLogger(__name__)


_SUPPORTED_MODELS = ["mmseg_deeplabv3p", "mmseg_segformer", "mmseg_unet"]
_CONFIG_HINTS: dict[str, str] = {
    "mmseg_deeplabv3p": "configs/deeplabv3plus/deeplabv3plus_r50-d8_512x1024_80k_cityscapes.py",
    "mmseg_segformer": "configs/segformer/segformer_mit-b0_8xb2-160k_ade20k-512x512.py",
    "mmseg_unet": "configs/unet/fcn-unet-s5-d16_4xb4-40k_drive-64x64.py",
}


class MMSegPlugin(BaseTrainerPlugin):
    def check_dependencies(self) -> tuple[bool, str | None]:
        missing: list[str] = []
        for mod in ("mmseg", "mmengine"):
            if find_spec(mod) is None:
                missing.append(mod)
        if missing:
            return (
                False,
                "Missing dependencies: "
                + ", ".join(missing)
                + ". Try: pip install yolo26-vision-hub[mmseg] (may require mmcv / CUDA wheels).",
            )
        return True, None

    def get_supported_models(self) -> list[str]:
        return list(_SUPPORTED_MODELS)

    def get_supported_tasks(self) -> list[str]:
        return ["segment"]

    def get_train_params_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "config_path": {
                    "type": "string",
                    "title": "Config Path",
                    "description": "Path to an MMSegmentation config .py file (hint: configs/... ).",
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
                    "default": 40,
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
        config_path = str((params or {}).get("config_path") or "").strip()
        if not config_path:
            hint = _CONFIG_HINTS.get(model) or "configs/..."
            raise ValueError(f"MMSeg requires params.config_path (e.g. {hint})")

        try:
            from mmengine.config import Config
            from mmengine.runner import Runner
        except Exception as e:
            raise ValueError("MMSegmentation dependencies not available") from e

        cfg = Config.fromfile(config_path)
        if (params or {}).get("work_dir"):
            cfg.work_dir = str((params or {})["work_dir"])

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
                cfg.custom_hooks.append({"type": hook_name, "tracker": tracker, "prefix": "mmseg/"})
            except Exception:
                logger.warning("Failed to attach SwanLab hook to MMSeg config; continuing")

        runner = Runner.from_cfg(cfg)
        try:
            return runner.train()
        finally:
            if tracker is not None:
                tracker.finish()

    def get_export_formats(self) -> list[str]:
        return []

    def export(self, **kwargs: Any) -> Any:
        raise ValueError("MMSeg export is not implemented (use MMSeg tooling)")

    def predict(self, **kwargs: Any) -> Any:
        raise ValueError("MMSeg predict is not implemented (use MMSeg inferencer tooling)")
