from __future__ import annotations

import subprocess
from typing import Any


def get_cuda_memory_info(device_index: int) -> dict[str, int]:
    import torch

    free, total = torch.cuda.mem_get_info(device_index)
    used = total - free
    return {"memory_total": int(total), "memory_free": int(free), "memory_used": int(used)}


def get_gpu_utilization(device_index: int) -> dict[str, int | None]:
    """
    Best-effort GPU utilization sampling.

    Returns utilization in percent when available, otherwise None.
    """

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={device_index}",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=1,
        ).strip()
        return {"utilization_gpu": int(out)}
    except Exception:
        return {"utilization_gpu": None}


def get_gpu_stats(device_index: int) -> dict[str, Any]:
    stats: dict[str, Any] = {"device_index": device_index}
    stats |= get_cuda_memory_info(device_index)
    stats |= get_gpu_utilization(device_index)
    return stats

