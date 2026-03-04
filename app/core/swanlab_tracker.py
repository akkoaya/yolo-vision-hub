from __future__ import annotations

import logging
from typing import Any, Literal

import swanlab


logger = logging.getLogger(__name__)

SwanLabMode = Literal["cloud", "local", "disabled"]


class SwanLabTracker:
    def __init__(
        self,
        project: str,
        experiment_name: str,
        config: dict[str, Any] | None = None,
        mode: SwanLabMode = "disabled",
        *,
        logdir: str | None = None,
    ) -> None:
        self.project = project
        self.experiment_name = experiment_name
        self.config = config or {}
        self.mode: SwanLabMode = mode
        self.logdir = logdir

        self._run = None
        self._init_run()

    def _init_run(self) -> None:
        if self.mode == "disabled":
            self._run = None
            return

        try:
            self._run = swanlab.init(
                project=self.project,
                experiment_name=self.experiment_name,
                config=self.config,
                mode=self.mode,
                logdir=self.logdir,
            )
        except Exception as e:
            if self.mode == "cloud":
                logger.warning("SwanLab cloud init failed, falling back to local: %s", e)
                self.mode = "local"
                self._run = swanlab.init(
                    project=self.project,
                    experiment_name=self.experiment_name,
                    config=self.config,
                    mode="local",
                    logdir=self.logdir,
                )
                return
            raise

    def _fallback_to_local(self, error: Exception) -> None:
        if self.mode != "cloud":
            return
        logger.warning("SwanLab cloud error, switching to local: %s", error)
        self.mode = "local"
        self._run = swanlab.init(
            project=self.project,
            experiment_name=self.experiment_name,
            config=self.config,
            mode="local",
            logdir=self.logdir,
        )

    def log_metrics(self, metrics: dict[str, Any], *, step: int | None = None) -> None:
        if self.mode == "disabled" or self._run is None:
            return

        try:
            self._run.log(metrics, step=step)
        except Exception as e:
            self._fallback_to_local(e)
            if self._run is None:
                return
            try:
                self._run.log(metrics, step=step)
            except Exception:
                logger.warning("SwanLab metric logging failed; continuing without tracking")

    def log_image(
        self,
        key: str,
        data_or_path: Any,
        *,
        caption: str | None = None,
        step: int | None = None,
    ) -> None:
        if self.mode == "disabled" or self._run is None:
            return

        payload = {key: swanlab.Image(data_or_path, caption=caption)}
        try:
            self._run.log(payload, step=step)
        except Exception as e:
            self._fallback_to_local(e)
            if self._run is None:
                return
            try:
                self._run.log(payload, step=step)
            except Exception:
                logger.warning("SwanLab image logging failed; continuing without tracking")

    def finish(self) -> None:
        if self.mode == "disabled" or self._run is None:
            return
        try:
            self._run.finish()
        except Exception:
            logger.warning("SwanLab finish failed; continuing without tracking")

