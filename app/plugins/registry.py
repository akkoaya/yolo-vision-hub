from __future__ import annotations

from dataclasses import dataclass

from app.plugins.base import BaseTrainerPlugin


class PluginNotFoundError(LookupError):
    pass


@dataclass(frozen=True)
class _Index:
    by_model: dict[str, BaseTrainerPlugin]
    by_task: dict[str, list[BaseTrainerPlugin]]


class PluginRegistry:
    _instance: "PluginRegistry | None" = None

    def __new__(cls) -> "PluginRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._index = _Index(by_model={}, by_task={})
        return cls._instance

    def clear(self) -> None:
        self._index.by_model.clear()
        self._index.by_task.clear()

    def register(self, plugin: BaseTrainerPlugin) -> None:
        for model in plugin.get_supported_models():
            if model in self._index.by_model:
                raise ValueError(f"Model '{model}' already registered")
            self._index.by_model[model] = plugin

        for task in plugin.get_supported_tasks():
            self._index.by_task.setdefault(task, []).append(plugin)

    def get_by_model(self, model: str) -> BaseTrainerPlugin:
        try:
            return self._index.by_model[model]
        except KeyError as e:
            raise PluginNotFoundError(f"No plugin found for model '{model}'") from e

    def get_by_task(self, task: str) -> list[BaseTrainerPlugin]:
        return list(self._index.by_task.get(task, []))

    def list_all(self) -> list[BaseTrainerPlugin]:
        seen: set[int] = set()
        plugins: list[BaseTrainerPlugin] = []
        for plugin in self._index.by_model.values():
            if id(plugin) in seen:
                continue
            seen.add(id(plugin))
            plugins.append(plugin)
        return plugins

