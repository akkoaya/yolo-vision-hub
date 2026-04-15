from __future__ import annotations

import asyncio

from app.config import Settings
from app.services import training_service
from app.ui.components.metric_chart import new_metrics_history, render_metrics_plot, update_metrics_history
from app.ui.pages.training_monitor import cancel_training_job, stream_training_monitor


def test_metric_chart_handles_missing_values() -> None:
    history = new_metrics_history()
    update_metrics_history(history, step=0, metrics={"metrics/precision(B)": 0.5})
    fig = render_metrics_plot(history)
    assert fig is not None


def test_stream_training_monitor_updates_progress_and_stops_on_completion(monkeypatch) -> None:
    class _FakePubSub:
        def __init__(self) -> None:
            self._messages = [
                {
                    "type": "message",
                    "data": b'{\"event\":\"metrics\",\"step\":1,\"metrics\":{\"metrics/precision(B)\":0.6}}',
                },
                {"type": "message", "data": b'{\"event\":\"completed\"}'},
            ]

        async def subscribe(self, *channels: str):  # type: ignore[no-untyped-def]
            return None

        async def get_message(self, ignore_subscribe_messages: bool = True, timeout: float | None = None):  # type: ignore[no-untyped-def]
            if self._messages:
                return self._messages.pop(0)
            return None

        async def unsubscribe(self, *channels: str):  # type: ignore[no-untyped-def]
            return None

        async def close(self) -> None:
            return None

    class _FakeRedis:
        def __init__(self) -> None:
            self._pubsub = _FakePubSub()

        async def lrange(self, key: str, start: int, end: int):  # type: ignore[no-untyped-def]
            if key.endswith(":logs:history"):
                return [b'{\"event\":\"started\"}']
            return []

        def pubsub(self) -> _FakePubSub:
            return self._pubsub

        async def close(self) -> None:
            return None

    import redis.asyncio as redis_async

    monkeypatch.setattr(redis_async, "from_url", lambda *_args, **_kwargs: _FakeRedis())

    async def _fake_get_job(settings, job_id: int):  # type: ignore[no-untyped-def]
        return {
            "job_id": job_id,
            "status": "running",
            "config": {"celery_task_id": "task-1", "params": {"epochs": 5}},
        }

    monkeypatch.setattr(training_service, "get_job", _fake_get_job)

    settings = Settings(_env_file=(), redis_url="redis://localhost:6379/0")

    async def _collect():  # type: ignore[no-untyped-def]
        items = []
        async for item in stream_training_monitor(settings, job_id=1, task_id=None, idle_timeout_s=0.5):
            items.append(item)
        return items

    items = asyncio.run(_collect())

    assert items[0][0] == "running"
    assert items[0][4] == "task-1"
    assert any(status == "completed" for status, *_ in items)
    assert any(progress == 40 for _status, progress, *_ in items)


def test_stream_training_monitor_returns_error_when_identifiers_missing() -> None:
    settings = Settings(_env_file=(), redis_url="redis://localhost:6379/0")

    async def _collect():  # type: ignore[no-untyped-def]
        items = []
        async for item in stream_training_monitor(settings, job_id=None, task_id=None, idle_timeout_s=0.5):
            items.append(item)
        return items

    items = asyncio.run(_collect())

    assert len(items) == 1
    status, progress, plot, message, resolved_task_id = items[0]
    assert status == "error"
    assert progress == 0
    assert plot is not None
    assert message == "Task ID is required (or provide a valid Job ID to resolve it)."
    assert resolved_task_id == ""


def test_cancel_training_job_delegates_to_service(monkeypatch) -> None:
    async def _fake_cancel_job(settings, job_id: int):  # type: ignore[no-untyped-def]
        return {"job_id": job_id, "status": "cancelling"}

    monkeypatch.setattr(training_service, "cancel_job", _fake_cancel_job)

    settings = Settings(_env_file=())
    res = asyncio.run(cancel_training_job(settings, job_id=123))
    assert res["status"] == "cancelling"
