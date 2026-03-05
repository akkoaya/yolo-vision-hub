from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select

from app.config import Settings
from app.models import AuditLog, User
from app.models.base import Base
from app.models.db import create_engine, create_session_maker


@dataclass(frozen=True)
class AuditLogPayload:
    audit_id: int
    user_id: int
    username: str | None
    action_type: str
    details: dict[str, Any]
    timestamp: str | None


async def _ensure_schema(settings: Settings) -> None:
    engine = create_engine(settings.database_url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await engine.dispose()


def _to_payload(log: AuditLog, *, username: str | None) -> AuditLogPayload:
    return AuditLogPayload(
        audit_id=int(log.id),
        user_id=int(log.user_id),
        username=str(username) if username is not None else None,
        action_type=str(log.action_type),
        details=dict(log.details_json or {}),
        timestamp=log.timestamp.isoformat() if log.timestamp else None,
    )


async def create_audit_log(
    settings: Settings,
    *,
    user_id: int,
    action_type: str,
    details: dict[str, Any] | None = None,
) -> AuditLogPayload:
    action_type = str(action_type).strip()
    if not action_type:
        raise ValueError("action_type is required")

    details_json = dict(details or {})

    await _ensure_schema(settings)
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        log = AuditLog(user_id=int(user_id), action_type=action_type, details_json=details_json)
        session.add(log)
        await session.commit()
        await session.refresh(log)

        user = await session.get(User, int(user_id))
        username = str(user.username) if user is not None else None
        payload = _to_payload(log, username=username)
    await engine.dispose()
    return payload


async def list_audit_logs(
    settings: Settings,
    *,
    page: int = 1,
    page_size: int = 50,
    user_id: int | None = None,
    action_prefix: str | None = None,
) -> dict[str, Any]:
    await _ensure_schema(settings)

    page = max(1, int(page))
    page_size = max(1, min(200, int(page_size)))
    offset = (page - 1) * page_size

    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        q = select(AuditLog, User.username).join(User, User.id == AuditLog.user_id)
        if user_id is not None and int(user_id) > 0:
            q = q.where(AuditLog.user_id == int(user_id))
        if action_prefix and action_prefix.strip():
            q = q.where(AuditLog.action_type.like(f"{action_prefix.strip()}%"))

        total_q = select(func.count()).select_from(q.subquery())
        total = await session.scalar(total_q)

        rows = (await session.execute(q.order_by(AuditLog.timestamp.desc()).offset(offset).limit(page_size))).all()
        items = [
            _to_payload(log, username=str(username) if username is not None else None).__dict__
            for log, username in rows
        ]

    await engine.dispose()
    return {"items": items, "page": page, "page_size": page_size, "total": int(total or 0)}

