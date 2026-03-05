from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from app.api.deps import require_role


router = APIRouter(prefix="/audit-logs", tags=["audit"])


@router.get("")
async def list_logs(
    request: Request,
    page: int = 1,
    page_size: int = 50,
    user_id: int | None = None,
    action_prefix: str | None = None,
    _admin=Depends(require_role("admin")),  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    from app.services.audit_log_service import list_audit_logs

    settings = request.app.state.settings
    return await list_audit_logs(
        settings,
        page=page,
        page_size=page_size,
        user_id=user_id,
        action_prefix=action_prefix,
    )

