from __future__ import annotations

from typing import Callable

from fastapi import Depends, HTTPException, Request

from app.services.auth_service import (
    ApiKeyValidationError,
    AuthenticatedUser,
    TokenValidationError,
    validate_api_key,
    validate_token,
)


async def get_current_user(request: Request) -> AuthenticatedUser:
    auth = (request.headers.get("Authorization") or "").strip()
    if not auth:
        raise HTTPException(status_code=401, detail="Not authenticated")

    settings = request.app.state.settings

    if auth.lower().startswith("bearer "):
        token = auth[len("bearer ") :].strip()
        if not token:
            raise HTTPException(status_code=401, detail="Not authenticated")
        try:
            return await validate_token(settings, token=token, token_type="access")
        except TokenValidationError as e:
            raise HTTPException(status_code=401, detail=str(e)) from e

    if auth.lower().startswith("apikey "):
        api_key = auth[len("apikey ") :].strip()
        if not api_key:
            raise HTTPException(status_code=401, detail="Not authenticated")
        try:
            return await validate_api_key(settings, api_key=api_key)
        except ApiKeyValidationError as e:
            raise HTTPException(status_code=401, detail=str(e)) from e

    raise HTTPException(status_code=401, detail="Not authenticated")


def require_role(*roles: str) -> Callable[..., AuthenticatedUser]:
    async def _dep(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        if user.role not in set(roles):
            raise HTTPException(status_code=403, detail="Forbidden")
        return user

    return _dep

