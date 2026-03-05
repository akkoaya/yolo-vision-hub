from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.deps import get_current_user, require_role

router = APIRouter(prefix="/auth", tags=["auth"])


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenPairResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=1)


class RefreshResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class RegisterRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    email: str = Field(min_length=3, max_length=255)
    password: str = Field(min_length=6, max_length=128)
    role: str = Field(default="trainer")


class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    role: str
    is_active: bool


class ApiKeyCreateRequest(BaseModel):
    user_id: int = Field(gt=0)


class ApiKeyCreateResponse(BaseModel):
    api_key: str


class ApiKeyRevokeResponse(BaseModel):
    revoked: bool


@router.post("/login", response_model=TokenPairResponse)
async def login(payload: LoginRequest, request: Request, background_tasks: BackgroundTasks) -> TokenPairResponse:
    from app.services.auth_service import InvalidCredentialsError, authenticate, create_token_pair

    settings = request.app.state.settings
    try:
        user = await authenticate(settings, username=payload.username, password=payload.password)
    except InvalidCredentialsError as e:
        raise HTTPException(status_code=401, detail=str(e)) from e

    access, refresh = create_token_pair(settings, user_id=user.id)

    from app.services.audit_log_service import create_audit_log

    background_tasks.add_task(
        create_audit_log,
        settings,
        user_id=int(user.id),
        action_type="auth.login",
        details={"username": user.username},
    )
    return TokenPairResponse(access_token=access, refresh_token=refresh)


@router.post("/refresh", response_model=RefreshResponse)
async def refresh(payload: RefreshRequest, request: Request) -> RefreshResponse:
    from app.services.auth_service import TokenValidationError, refresh_access_token

    settings = request.app.state.settings
    try:
        access = await refresh_access_token(settings, refresh_token=payload.refresh_token)
    except TokenValidationError as e:
        raise HTTPException(status_code=401, detail=str(e)) from e
    return RefreshResponse(access_token=access)


@router.get("/me", response_model=UserResponse)
async def me(user=Depends(get_current_user)):  # type: ignore[no-untyped-def]
    return UserResponse(
        id=user.id,
        username=user.username,
        email=user.email,
        role=user.role,
        is_active=user.is_active,
    )


@router.post("/register", response_model=UserResponse, status_code=201)
async def register(
    payload: RegisterRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    admin=Depends(require_role("admin")),  # type: ignore[no-untyped-def]
) -> UserResponse:
    from app.services.auth_service import register_user

    settings = request.app.state.settings
    try:
        user = await register_user(
            settings,
            username=payload.username,
            email=payload.email,
            password=payload.password,
            role=payload.role,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    from app.services.audit_log_service import create_audit_log

    background_tasks.add_task(
        create_audit_log,
        settings,
        user_id=int(admin.id),
        action_type="user.register",
        details={"created_user_id": int(user.id), "created_username": user.username, "role": user.role},
    )
    return UserResponse(
        id=user.id,
        username=user.username,
        email=user.email,
        role=user.role,
        is_active=user.is_active,
    )


@router.post("/api-keys", response_model=ApiKeyCreateResponse, status_code=201)
async def create_api_key(
    payload: ApiKeyCreateRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    admin=Depends(require_role("admin")),  # type: ignore[no-untyped-def]
) -> ApiKeyCreateResponse:
    from app.services.auth_service import generate_api_key

    settings = request.app.state.settings
    try:
        api_key = await generate_api_key(settings, user_id=payload.user_id)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    from app.services.audit_log_service import create_audit_log

    background_tasks.add_task(
        create_audit_log,
        settings,
        user_id=int(admin.id),
        action_type="user.create_api_key",
        details={"user_id": int(payload.user_id)},
    )
    return ApiKeyCreateResponse(api_key=api_key)


@router.delete("/api-keys/{api_key}", response_model=ApiKeyRevokeResponse)
async def delete_api_key(
    api_key: str,
    request: Request,
    background_tasks: BackgroundTasks,
    admin=Depends(require_role("admin")),  # type: ignore[no-untyped-def]
) -> ApiKeyRevokeResponse:
    from app.services.auth_service import revoke_api_key

    settings = request.app.state.settings
    revoked = await revoke_api_key(settings, api_key=api_key)

    from app.services.audit_log_service import create_audit_log

    background_tasks.add_task(
        create_audit_log,
        settings,
        user_id=int(admin.id),
        action_type="user.revoke_api_key",
        details={"revoked": bool(revoked)},
    )
    return ApiKeyRevokeResponse(revoked=bool(revoked))
