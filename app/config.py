from __future__ import annotations

import os
import secrets
from functools import lru_cache
import json
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _generate_jwt_secret() -> SecretStr:
    return SecretStr(secrets.token_urlsafe(48))


_COMPOSE_SERVICE_HOST_FALLBACKS = {
    "postgres": "localhost",
    "redis": "localhost",
}


def _is_running_in_container() -> bool:
    return os.path.exists("/.dockerenv")


def normalize_runtime_service_url(url: str) -> str:
    if not url or _is_running_in_container():
        return url

    parsed = urlsplit(url)
    hostname = parsed.hostname
    replacement_host = _COMPOSE_SERVICE_HOST_FALLBACKS.get(hostname or "")
    if replacement_host is None:
        return url

    userinfo = ""
    if parsed.username is not None:
        userinfo = parsed.username
        if parsed.password is not None:
            userinfo = f"{userinfo}:{parsed.password}"
        userinfo = f"{userinfo}@"

    port = f":{parsed.port}" if parsed.port is not None else ""
    netloc = f"{userinfo}{replacement_host}{port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        enable_decoding=False,
        extra="ignore",
    )

    environment: Literal["development", "testing", "production"] = "development"

    database_url: str = "postgresql+asyncpg://postgres@localhost:5432/vision_hub"
    redis_url: str = "redis://localhost:6379/0"

    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost",
            "http://127.0.0.1",
            "http://localhost:7860",
            "http://127.0.0.1:7860",
        ]
    )

    jwt_secret: SecretStr = Field(default_factory=_generate_jwt_secret)
    jwt_algorithm: str = "HS256"
    jwt_access_token_exp_minutes: int = 15
    jwt_refresh_token_exp_days: int = 7

    bcrypt_rounds: int = 12

    swanlab_mode: Literal["cloud", "local", "disabled"] = "disabled"
    swanlab_api_key: SecretStr | None = None
    swanlab_project: str = "vision-hub"
    swanlab_experiment_name: str = "default"
    swanlab_base_url: str | None = None

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, v: Any) -> Any:
        if isinstance(v, str):
            s = v.strip()
            if not s:
                return []
            if s.startswith("["):
                return json.loads(s)
            return [p.strip() for p in s.split(",") if p.strip()]
        return v

    @model_validator(mode="after")
    def _normalize_service_urls(self) -> "Settings":
        self.database_url = normalize_runtime_service_url(self.database_url)
        self.redis_url = normalize_runtime_service_url(self.redis_url)
        return self


def load_settings(*, env_file: str | tuple[str, ...] | None = None) -> Settings:
    """
    Load settings from environment variables and optional dotenv files.

    Environment-specific overrides:
    - If ENVIRONMENT is set (development/testing/production), `load_settings()`
      will also try `.env.<environment>` after `.env`.
    """

    if env_file is not None:
        return Settings(_env_file=env_file)

    env = (os.environ.get("ENVIRONMENT") or "").strip().lower()
    dotenv_files: tuple[str, ...] = (".env",)
    if env in {"development", "testing", "production"}:
        dotenv_files = (".env", f".env.{env}")

    return Settings(_env_file=dotenv_files)


@lru_cache
def get_settings() -> Settings:
    return load_settings()
