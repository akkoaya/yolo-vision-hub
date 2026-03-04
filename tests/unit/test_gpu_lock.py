from __future__ import annotations

import asyncio

from app.core.device import GpuLockManager


class _FakeRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}

    async def set(self, key: str, value: str, *, nx: bool = False, ex: int | None = None):  # type: ignore[no-untyped-def]
        if nx and key in self.kv:
            return None
        self.kv[key] = value
        return True

    async def get(self, key: str):  # type: ignore[no-untyped-def]
        return self.kv.get(key)

    async def rpush(self, key: str, value: str):  # type: ignore[no-untyped-def]
        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    async def lpos(self, key: str, value: str):  # type: ignore[no-untyped-def]
        lst = self.lists.get(key, [])
        try:
            return lst.index(value)
        except ValueError:
            return None

    async def lindex(self, key: str, index: int):  # type: ignore[no-untyped-def]
        lst = self.lists.get(key, [])
        if 0 <= index < len(lst):
            return lst[index]
        return None

    async def lpop(self, key: str):  # type: ignore[no-untyped-def]
        lst = self.lists.get(key, [])
        if not lst:
            return None
        return lst.pop(0)

    async def lrem(self, key: str, count: int, value: str):  # type: ignore[no-untyped-def]
        lst = self.lists.get(key, [])
        removed = 0
        kept: list[str] = []
        for item in lst:
            if item == value and (count == 0 or removed < count):
                removed += 1
                continue
            kept.append(item)
        self.lists[key] = kept
        return removed

    async def eval(self, script: str, numkeys: int, *keys_and_args: str):  # type: ignore[no-untyped-def]
        key = keys_and_args[0]
        token = keys_and_args[1]
        if self.kv.get(key) == token:
            del self.kv[key]
            return 1
        return 0


def test_gpu_lock_acquire_release_and_queue() -> None:
    async def _run() -> None:
        redis = _FakeRedis()
        lm = GpuLockManager(redis, lock_ttl_s=30)

        r1 = await lm.acquire_gpu("cuda:0", job_id="job1")
        assert r1.acquired is True

        r2 = await lm.acquire_gpu("cuda:0", job_id="job2")
        assert r2.acquired is False
        assert r2.queue_position == 1

        released_wrong = await lm.release_gpu("cuda:0", token="job2")
        assert released_wrong is False

        released = await lm.release_gpu("cuda:0", token="job1")
        assert released is True

        r2b = await lm.acquire_gpu("cuda:0", job_id="job2", wait=True, wait_timeout_s=0.5, poll_interval_s=0.01)
        assert r2b.acquired is True

    asyncio.run(_run())

