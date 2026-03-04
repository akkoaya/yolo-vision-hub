from __future__ import annotations

import sys
from importlib import metadata

from fastapi import APIRouter


router = APIRouter(prefix="/system", tags=["system"])


def _get_app_version() -> str:
    try:
        return metadata.version("yolo26-vision-hub")
    except Exception:
        return "unknown"


@router.get("/info")
async def system_info() -> dict:
    # Device and plugin details are filled in by later phases; keep schema stable now.
    return {
        "version": _get_app_version(),
        "python": sys.version.split()[0],
        "devices": [{"id": "cpu", "type": "cpu", "name": "CPU"}],
        "plugins": [],
    }

