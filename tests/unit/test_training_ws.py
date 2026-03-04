from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import Settings
import app.main as main


class _FakePubSub:
    def __init__(self) -> None:
        self._messages = [{"type": "message", "data": b"live-log"}]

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
        return [b"history-1", b"history-2"]

    def pubsub(self) -> _FakePubSub:
        return self._pubsub

    async def close(self) -> None:
        return None


def test_ws_sends_history_then_stream(monkeypatch) -> None:
    import redis.asyncio as redis_async

    monkeypatch.setattr(redis_async, "from_url", lambda *_args, **_kwargs: _FakeRedis())

    app = main.create_app(settings=Settings(_env_file=()))
    with TestClient(app) as client:
        with client.websocket_connect("/ws/training/test-task") as ws:
            assert ws.receive_text() == "history-1"
            assert ws.receive_text() == "history-2"
            assert ws.receive_text() == "live-log"

