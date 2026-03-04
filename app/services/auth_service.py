from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import bcrypt
from jose import jwt
from jose.exceptions import ExpiredSignatureError, JWTError
from sqlalchemy import select

from app.config import Settings
from app.models import User
from app.models.base import Base
from app.models.db import create_engine, create_session_maker


ALLOWED_ROLES: set[str] = {"admin", "trainer", "readonly"}


class InvalidCredentialsError(ValueError):
    pass


class TokenValidationError(ValueError):
    pass


class ApiKeyValidationError(ValueError):
    pass


@dataclass(frozen=True)
class AuthenticatedUser:
    id: int
    username: str
    email: str
    role: str
    is_active: bool


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _to_auth_user(user: User) -> AuthenticatedUser:
    return AuthenticatedUser(
        id=int(user.id),
        username=str(user.username),
        email=str(user.email),
        role=str(user.role),
        is_active=bool(user.is_active),
    )


def hash_password(password: str, *, rounds: int) -> str:
    pw = password.encode("utf-8")
    salt = bcrypt.gensalt(rounds=int(rounds))
    return bcrypt.hashpw(pw, salt).decode("utf-8")


def verify_password(password: str, *, hashed_password: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), hashed_password.encode("utf-8"))
    except Exception:
        return False


def hash_api_key(api_key: str) -> str:
    digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def _encode_token(
    settings: Settings,
    *,
    user_id: int,
    token_type: Literal["access", "refresh"],
    expires_delta: timedelta,
) -> str:
    now = _now_utc()
    payload = {
        "sub": str(int(user_id)),
        "type": token_type,
        "iat": int(now.timestamp()),
        "exp": int((now + expires_delta).timestamp()),
    }
    secret = settings.jwt_secret.get_secret_value()
    return jwt.encode(payload, secret, algorithm=str(settings.jwt_algorithm))


def create_token_pair(settings: Settings, *, user_id: int) -> tuple[str, str]:
    access = _encode_token(
        settings,
        user_id=user_id,
        token_type="access",
        expires_delta=timedelta(minutes=int(settings.jwt_access_token_exp_minutes)),
    )
    refresh = _encode_token(
        settings,
        user_id=user_id,
        token_type="refresh",
        expires_delta=timedelta(days=int(settings.jwt_refresh_token_exp_days)),
    )
    return access, refresh


async def _ensure_schema(settings: Settings) -> None:
    engine = create_engine(settings.database_url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await engine.dispose()


async def register_user(
    settings: Settings,
    *,
    username: str,
    email: str,
    password: str,
    role: str,
) -> AuthenticatedUser:
    role = role.strip().lower()
    if role not in ALLOWED_ROLES:
        raise ValueError(f"Invalid role: {role}")

    await _ensure_schema(settings)

    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        existing = await session.scalar(select(User).where(User.username == username))
        if existing is not None:
            raise ValueError("Username already exists")

        existing_email = await session.scalar(select(User).where(User.email == email))
        if existing_email is not None:
            raise ValueError("Email already exists")

        user = User(
            username=username,
            email=email,
            hashed_password=hash_password(password, rounds=int(settings.bcrypt_rounds)),
            role=role,
            is_active=True,
            api_keys=[],
        )
        session.add(user)
        await session.commit()
        await session.refresh(user)

    await engine.dispose()
    return _to_auth_user(user)


async def authenticate(settings: Settings, *, username: str, password: str) -> AuthenticatedUser:
    await _ensure_schema(settings)

    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        user = await session.scalar(select(User).where(User.username == username))
        if user is None or not user.is_active:
            raise InvalidCredentialsError("Invalid credentials")

        if not verify_password(password, hashed_password=user.hashed_password):
            raise InvalidCredentialsError("Invalid credentials")

        auth_user = _to_auth_user(user)

    await engine.dispose()
    return auth_user


async def validate_token(
    settings: Settings,
    *,
    token: str,
    token_type: Literal["access", "refresh"] = "access",
) -> AuthenticatedUser:
    secret = settings.jwt_secret.get_secret_value()
    try:
        payload = jwt.decode(token, secret, algorithms=[str(settings.jwt_algorithm)])
    except ExpiredSignatureError as e:
        raise TokenValidationError("Token expired") from e
    except JWTError as e:
        raise TokenValidationError("Invalid token") from e

    if payload.get("type") != token_type:
        raise TokenValidationError("Invalid token type")

    sub = payload.get("sub")
    try:
        user_id = int(sub)
    except Exception as e:
        raise TokenValidationError("Invalid token subject") from e

    await _ensure_schema(settings)
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        user = await session.get(User, user_id)
        if user is None or not user.is_active:
            raise TokenValidationError("User inactive or not found")
        auth_user = _to_auth_user(user)
    await engine.dispose()

    return auth_user


async def refresh_access_token(settings: Settings, *, refresh_token: str) -> str:
    user = await validate_token(settings, token=refresh_token, token_type="refresh")
    access, _refresh = create_token_pair(settings, user_id=user.id)
    return access


async def validate_api_key(settings: Settings, *, api_key: str) -> AuthenticatedUser:
    await _ensure_schema(settings)
    needle_hashed = hash_api_key(api_key)

    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    auth_user: AuthenticatedUser | None = None
    async with session_maker() as session:
        users = (await session.execute(select(User))).scalars().all()
        for user in users:
            if not user.is_active:
                continue
            keys = list(user.api_keys or [])
            if api_key in keys or needle_hashed in keys:
                auth_user = _to_auth_user(user)
                break
    await engine.dispose()

    if auth_user is None:
        raise ApiKeyValidationError("Invalid API key")
    return auth_user


async def generate_api_key(settings: Settings, *, user_id: int) -> str:
    await _ensure_schema(settings)

    raw = "vh_" + secrets.token_urlsafe(32)
    stored = hash_api_key(raw)

    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        user = await session.get(User, int(user_id))
        if user is None:
            raise ValueError("User not found")
        if not user.is_active:
            raise ValueError("User inactive")
        user.api_keys = [*list(user.api_keys or []), stored]
        await session.commit()
    await engine.dispose()

    return raw


async def revoke_api_key(settings: Settings, *, api_key: str) -> bool:
    await _ensure_schema(settings)
    needle_hashed = hash_api_key(api_key)

    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    revoked = False
    async with session_maker() as session:
        users = (await session.execute(select(User))).scalars().all()
        for user in users:
            keys = list(user.api_keys or [])
            new_keys = [k for k in keys if k not in {api_key, needle_hashed}]
            if new_keys != keys:
                user.api_keys = new_keys
                revoked = True
        if revoked:
            await session.commit()
    await engine.dispose()

    return revoked


async def set_user_active(settings: Settings, *, user_id: int, is_active: bool) -> None:
    await _ensure_schema(settings)
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        user = await session.get(User, int(user_id))
        if user is None:
            raise ValueError("User not found")
        user.is_active = bool(is_active)
        await session.commit()
    await engine.dispose()


async def set_user_role(settings: Settings, *, user_id: int, role: str) -> None:
    role = role.strip().lower()
    if role not in ALLOWED_ROLES:
        raise ValueError(f"Invalid role: {role}")

    await _ensure_schema(settings)
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        user = await session.get(User, int(user_id))
        if user is None:
            raise ValueError("User not found")
        user.role = role
        await session.commit()
    await engine.dispose()
