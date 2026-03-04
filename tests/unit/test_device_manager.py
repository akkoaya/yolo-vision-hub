from __future__ import annotations

import pytest

from app.core.device import DeviceManager


class _FakeTorch:
    class _Cuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_count() -> int:
            return 2

        @staticmethod
        def get_device_properties(idx: int):
            class _Props:
                name = f"GPU-{idx}"
                total_memory = 1024 * 1024 * 1024

            return _Props()

        @staticmethod
        def mem_get_info(idx: int):
            return (512 * 1024 * 1024, 1024 * 1024 * 1024)

    cuda = _Cuda()


def test_get_available_devices_includes_cpu_and_gpus() -> None:
    dm = DeviceManager(torch_module=_FakeTorch)
    devices = dm.get_available_devices()
    assert any(d.id == "cpu" for d in devices)
    assert any(d.id == "cuda:0" for d in devices)
    assert any(d.id == "cuda:1" for d in devices)


def test_select_device_validation() -> None:
    dm = DeviceManager(torch_module=_FakeTorch)
    assert dm.select_device("cuda:0").id == "cuda:0"
    with pytest.raises(ValueError):
        dm.select_device("cuda:99")

