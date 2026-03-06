from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import Settings
import app.main as main
from app.ui.gradio_i18n import UI_I18N


async def _always_true(*args, **kwargs):  # type: ignore[no-untyped-def]
    return True


def test_health_ok_shape(monkeypatch) -> None:
    monkeypatch.setattr(main, "check_db", _always_true)
    monkeypatch.setattr(main, "check_redis", _always_true)

    settings = Settings(_env_file=(), cors_origins=["https://example.com"])
    app = main.create_app(settings=settings, mount_ui=False)

    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        assert res.json() == {"status": "ok", "db": "connected", "redis": "connected"}


def test_cors_headers(monkeypatch) -> None:
    monkeypatch.setattr(main, "check_db", _always_true)
    monkeypatch.setattr(main, "check_redis", _always_true)

    origin = "https://cors.example"
    settings = Settings(_env_file=(), cors_origins=[origin])
    app = main.create_app(settings=settings, mount_ui=False)

    with TestClient(app) as client:
        res = client.options(
            "/health",
            headers={"Origin": origin, "Access-Control-Request-Method": "GET"},
        )
        assert res.status_code == 200
        assert res.headers.get("access-control-allow-origin") == origin


def test_error_format_for_404(monkeypatch) -> None:
    monkeypatch.setattr(main, "check_db", _always_true)
    monkeypatch.setattr(main, "check_redis", _always_true)

    app = main.create_app(settings=Settings(_env_file=()), mount_ui=False)
    with TestClient(app) as client:
        res = client.get("/does-not-exist")
        assert res.status_code == 404
        payload = res.json()
        assert payload["error"]["code"] == "HTTP_404"
        assert "message" in payload["error"]
        assert "details" in payload["error"]


def test_error_format_for_500(monkeypatch) -> None:
    monkeypatch.setattr(main, "check_db", _always_true)
    monkeypatch.setattr(main, "check_redis", _always_true)

    app = main.create_app(settings=Settings(_env_file=()), mount_ui=False)

    def boom():  # type: ignore[no-untyped-def]
        raise RuntimeError("boom")

    app.add_api_route("/boom", boom, methods=["GET"])

    with TestClient(app, raise_server_exceptions=False) as client:
        res = client.get("/boom")
        assert res.status_code == 500
        assert res.json()["error"]["code"] == "INTERNAL_SERVER_ERROR"


def test_mount_gradio_passes_i18n_instance(monkeypatch) -> None:
    import gradio as gr
    from fastapi import FastAPI

    import app.ui.app as ui_app

    app = FastAPI()
    fake_demo = object()
    captured: dict[str, object] = {}

    monkeypatch.setattr(ui_app, "create_gradio_app", lambda: fake_demo)

    def _fake_mount(app_obj, blocks, path, **kwargs):  # type: ignore[no-untyped-def]
        captured["app"] = app_obj
        captured["blocks"] = blocks
        captured["path"] = path
        captured["kwargs"] = kwargs
        return app_obj

    monkeypatch.setattr(gr, "mount_gradio_app", _fake_mount)

    mounted = main.mount_gradio(app)
    assert mounted is app
    assert captured["blocks"] is fake_demo
    assert captured["path"] == "/"
    assert isinstance(captured["kwargs"], dict)
    assert captured["kwargs"]["i18n"] is UI_I18N
