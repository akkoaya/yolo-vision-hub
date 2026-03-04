from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import Settings
import app.main as main


async def _always_true(*args, **kwargs):  # type: ignore[no-untyped-def]
    return True


def test_system_info_endpoint(monkeypatch) -> None:
    monkeypatch.setattr(main, "check_db", _always_true)
    monkeypatch.setattr(main, "check_redis", _always_true)

    app = main.create_app(settings=Settings(_env_file=()))
    with TestClient(app) as client:
        res = client.get("/api/v1/system/info")
        assert res.status_code == 200
        payload = res.json()
        assert "devices" in payload
        assert "plugins" in payload
        assert "version" in payload


def test_swagger_docs_accessible(monkeypatch) -> None:
    monkeypatch.setattr(main, "check_db", _always_true)
    monkeypatch.setattr(main, "check_redis", _always_true)

    app = main.create_app(settings=Settings(_env_file=()))
    with TestClient(app) as client:
        res = client.get("/docs")
        assert res.status_code == 200
        assert "Swagger UI" in res.text

