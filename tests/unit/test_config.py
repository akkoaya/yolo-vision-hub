from __future__ import annotations

from app.config import load_settings


def test_load_settings_defaults() -> None:
    s = load_settings(env_file=())
    assert s.database_url
    assert s.redis_url
    assert s.jwt_secret.get_secret_value()


def test_load_settings_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://u@localhost:5432/db1")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/9")
    monkeypatch.setenv("JWT_SECRET", "unit-test-secret")
    monkeypatch.setenv("CORS_ORIGINS", "https://a.example, https://b.example")

    s = load_settings(env_file=())
    assert s.database_url.endswith("/db1")
    assert s.redis_url.endswith("/9")
    assert s.jwt_secret.get_secret_value() == "unit-test-secret"
    assert s.cors_origins == ["https://a.example", "https://b.example"]


def test_load_settings_from_dotenv(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("DATABASE_URL=postgresql+asyncpg://u@localhost:5432/from_env_file\n", encoding="utf-8")

    s = load_settings(env_file=str(dotenv_path))
    assert s.database_url.endswith("/from_env_file")
