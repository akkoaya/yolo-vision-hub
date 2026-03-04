from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseTrainerPlugin(ABC):
    def check_dependencies(self) -> tuple[bool, str | None]:
        """
        Optional dependency self-check at registration time.

        Returns:
        - (True, None) when dependencies are satisfied
        - (False, <actionable message>) when dependencies are missing
        """

        return True, None

    @abstractmethod
    def get_supported_models(self) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def get_supported_tasks(self) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def get_train_params_schema(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def train(self, **kwargs: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def get_export_formats(self) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def export(self, **kwargs: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def predict(self, **kwargs: Any) -> Any:
        raise NotImplementedError
