from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from time import monotonic
from typing import Any, Literal, Protocol


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeviceInfo:
    id: str
    type: Literal["cpu", "gpu"]
    name: str
    memory_total: int | None = None
    memory_free: int | None = None


class DeviceManager:
    def __init__(self, torch_module: Any | None = None) -> None:
        self._torch = torch_module

    def _get_torch(self):  # type: ignore[no-untyped-def]
        if self._torch is not None:
            return self._torch
        try:
            import torch  # type: ignore

            self._torch = torch
            return torch
        except Exception:
            return None

    def get_available_devices(self) -> list[DeviceInfo]:
        memory_total = None
        memory_free = None
        try:
            import psutil

            vm = psutil.virtual_memory()
            memory_total = int(vm.total)
            memory_free = int(vm.available)
        except Exception:
            pass

        devices: list[DeviceInfo] = [
            DeviceInfo(id="cpu", type="cpu", name="CPU", memory_total=memory_total, memory_free=memory_free)
        ]

        torch = self._get_torch()
        if torch is None:
            return devices

        if not getattr(torch.cuda, "is_available", lambda: False)():
            return devices

        count = int(torch.cuda.device_count())
        for idx in range(count):
            props = torch.cuda.get_device_properties(idx)
            free, total = torch.cuda.mem_get_info(idx)
            devices.append(
                DeviceInfo(
                    id=f"cuda:{idx}",
                    type="gpu",
                    name=str(getattr(props, "name", f"cuda:{idx}")),
                    memory_total=int(getattr(props, "total_memory", total)),
                    memory_free=int(free),
                )
            )

        return devices

    def select_device(self, device_id: str) -> DeviceInfo:
        device_id = device_id.strip().lower()
        if device_id == "cpu":
            device_id = "cpu"

        available = {d.id: d for d in self.get_available_devices()}
        if device_id not in available:
            raise ValueError(f"Device '{device_id}' is unavailable")
        return available[device_id]


class _RedisLike(Protocol):
    async def set(self, key: str, value: str, *, nx: bool = False, ex: int | None = None) -> Any: ...

    async def get(self, key: str) -> Any: ...

    async def rpush(self, key: str, value: str) -> Any: ...

    async def lpos(self, key: str, value: str) -> Any: ...

    async def lindex(self, key: str, index: int) -> Any: ...

    async def lpop(self, key: str) -> Any: ...

    async def lrem(self, key: str, count: int, value: str) -> Any: ...

    async def eval(self, script: str, numkeys: int, *keys_and_args: str) -> Any: ...


_RELEASE_LUA = """
if redis.call('get', KEYS[1]) == ARGV[1] then
  return redis.call('del', KEYS[1])
else
  return 0
end
"""


@dataclass(frozen=True)
class GpuAcquireResult:
    acquired: bool
    token: str
    queue_position: int | None


class GpuLockManager:
    def __init__(
        self,
        redis_client: _RedisLike,
        *,
        namespace: str = "gpu_lock",
        lock_ttl_s: int = 60 * 60,
    ) -> None:
        self._redis = redis_client
        self._ns = namespace
        self._ttl_s = lock_ttl_s

    def _lock_key(self, device_id: str) -> str:
        return f"{self._ns}:lock:{device_id}"

    def _queue_key(self, device_id: str) -> str:
        return f"{self._ns}:queue:{device_id}"

    async def is_gpu_available(self, device_id: str) -> bool:
        return (await self._redis.get(self._lock_key(device_id))) is None

    async def acquire_gpu(
        self,
        device_id: str,
        *,
        job_id: str | None = None,
        wait: bool = False,
        wait_timeout_s: float = 0.0,
        poll_interval_s: float = 0.5,
    ) -> GpuAcquireResult:
        token = job_id or uuid.uuid4().hex
        lock_key = self._lock_key(device_id)
        queue_key = self._queue_key(device_id)

        acquired = bool(await self._redis.set(lock_key, token, nx=True, ex=self._ttl_s))
        if acquired:
            await self._redis.lrem(queue_key, 0, token)
            return GpuAcquireResult(acquired=True, token=token, queue_position=0)

        # enqueue once
        pos = await self._redis.lpos(queue_key, token)
        if pos is None:
            await self._redis.rpush(queue_key, token)
            pos = await self._redis.lpos(queue_key, token)

        if not wait:
            return GpuAcquireResult(acquired=False, token=token, queue_position=(int(pos) + 1) if pos is not None else None)

        deadline = monotonic() + float(wait_timeout_s) if wait_timeout_s > 0 else None
        while True:
            front = await self._redis.lindex(queue_key, 0)
            if front == token and await self.is_gpu_available(device_id):
                acquired = bool(await self._redis.set(lock_key, token, nx=True, ex=self._ttl_s))
                if acquired:
                    await self._redis.lpop(queue_key)
                    return GpuAcquireResult(acquired=True, token=token, queue_position=0)

            if deadline is not None and monotonic() >= deadline:
                pos = await self._redis.lpos(queue_key, token)
                return GpuAcquireResult(acquired=False, token=token, queue_position=(int(pos) + 1) if pos is not None else None)

            await asyncio.sleep(poll_interval_s)

    async def release_gpu(self, device_id: str, *, token: str) -> bool:
        lock_key = self._lock_key(device_id)
        queue_key = self._queue_key(device_id)
        released = int(await self._redis.eval(_RELEASE_LUA, 1, lock_key, token)) == 1
        await self._redis.lrem(queue_key, 0, token)
        return released
