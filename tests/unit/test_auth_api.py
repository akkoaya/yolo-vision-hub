from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.plugins import BaseTrainerPlugin, PluginRegistry
from app.services.auth_service import create_token_pair, register_user, set_user_active, set_user_role
import app.main as main


class _DummyAsyncResult:
    def __init__(self, task_id: str) -> None:
        self.id = task_id


class _DummyPlugin(BaseTrainerPlugin):
    def get_supported_models(self) -> list[str]:
        return ["dummy"]

    def get_supported_tasks(self) -> list[str]:
        return ["detect"]

    def get_train_params_schema(self) -> dict:
        return {}

    def train(self, **kwargs):  # type: ignore[no-untyped-def]
        return {"ok": True}

    def get_export_formats(self) -> list[str]:
        return ["onnx"]

    def export(self, **kwargs):  # type: ignore[no-untyped-def]
        return "out.onnx"

    def predict(self, **kwargs):  # type: ignore[no-untyped-def]
        return []


def _make_app(tmp_path: Path, **settings_overrides) -> TestClient:
    db_path = tmp_path / "auth.db"
    settings = Settings(
        _env_file=(),
        database_url=f"sqlite+aiosqlite:///{db_path}",
        redis_url="redis://localhost:6379/0",
        bcrypt_rounds=4,
        **settings_overrides,
    )
    app = main.create_app(settings=settings)
    return TestClient(app)


def test_login_success_returns_access_and_refresh_tokens(tmp_path) -> None:
    client = _make_app(tmp_path)
    settings = client.app.state.settings
    asyncio.run(register_user(settings, username="alice", email="a@example.com", password="pw123456", role="trainer"))

    with client:
        res = client.post("/api/v1/auth/login", json={"username": "alice", "password": "pw123456"})
        assert res.status_code == 200
        payload = res.json()
        assert payload["access_token"]
        assert payload["refresh_token"]
        assert payload["token_type"] == "bearer"


def test_login_invalid_credentials_returns_401_generic(tmp_path) -> None:
    client = _make_app(tmp_path)
    settings = client.app.state.settings
    asyncio.run(register_user(settings, username="alice", email="a@example.com", password="pw123456", role="trainer"))

    with client:
        res = client.post("/api/v1/auth/login", json={"username": "alice", "password": "wrong"})
        assert res.status_code == 401
        body = res.json()
        assert body["error"]["message"] == "Invalid credentials"


def test_refresh_issues_new_access_token(tmp_path) -> None:
    client = _make_app(tmp_path)
    settings = client.app.state.settings
    asyncio.run(register_user(settings, username="alice", email="a@example.com", password="pw123456", role="trainer"))

    with client:
        res = client.post("/api/v1/auth/login", json={"username": "alice", "password": "pw123456"})
        refresh_token = res.json()["refresh_token"]

        res2 = client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_token})
        assert res2.status_code == 200
        assert res2.json()["access_token"]


def test_expired_access_token_returns_401(tmp_path) -> None:
    client = _make_app(tmp_path, jwt_access_token_exp_minutes=-1)
    settings = client.app.state.settings
    user = asyncio.run(
        register_user(settings, username="alice", email="a@example.com", password="pw123456", role="trainer")
    )
    access, _refresh = create_token_pair(settings, user_id=user.id)

    with client:
        res = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {access}"})
        assert res.status_code == 401
        assert res.json()["error"]["message"] == "Token expired"


def test_register_and_api_key_management_admin_only(tmp_path) -> None:
    client = _make_app(tmp_path)
    settings = client.app.state.settings
    admin = asyncio.run(
        register_user(settings, username="admin", email="admin@example.com", password="pw123456", role="admin")
    )
    trainer = asyncio.run(
        register_user(settings, username="trainer", email="t@example.com", password="pw123456", role="trainer")
    )
    admin_access, _ = create_token_pair(settings, user_id=admin.id)
    trainer_access, _ = create_token_pair(settings, user_id=trainer.id)

    with client:
        res_forbidden = client.post(
            "/api/v1/auth/register",
            json={"username": "bob", "email": "b@example.com", "password": "pw123456", "role": "trainer"},
            headers={"Authorization": f"Bearer {trainer_access}"},
        )
        assert res_forbidden.status_code == 403

        res_ok = client.post(
            "/api/v1/auth/register",
            json={"username": "bob", "email": "b@example.com", "password": "pw123456", "role": "trainer"},
            headers={"Authorization": f"Bearer {admin_access}"},
        )
        assert res_ok.status_code == 201

        res_key_forbidden = client.post(
            "/api/v1/auth/api-keys",
            json={"user_id": admin.id},
            headers={"Authorization": f"Bearer {trainer_access}"},
        )
        assert res_key_forbidden.status_code == 403

        res_key_ok = client.post(
            "/api/v1/auth/api-keys",
            json={"user_id": admin.id},
            headers={"Authorization": f"Bearer {admin_access}"},
        )
        assert res_key_ok.status_code == 201
        assert res_key_ok.json()["api_key"]


def test_rbac_enforced_on_training_create_and_view(tmp_path, monkeypatch) -> None:
    registry = PluginRegistry()
    registry.clear()
    registry.register(_DummyPlugin())

    # Patch celery enqueue to avoid broker dependency.
    import app.tasks.training_tasks as tasks_mod

    monkeypatch.setattr(tasks_mod.train_task, "delay", lambda **kwargs: _DummyAsyncResult("task-123"))

    client = _make_app(tmp_path)
    settings = client.app.state.settings
    trainer = asyncio.run(
        register_user(settings, username="trainer", email="t@example.com", password="pw123456", role="trainer")
    )
    readonly = asyncio.run(
        register_user(settings, username="ro", email="ro@example.com", password="pw123456", role="readonly")
    )
    trainer_access, _ = create_token_pair(settings, user_id=trainer.id)
    readonly_access, _ = create_token_pair(settings, user_id=readonly.id)

    dataset_file = tmp_path / "data.yaml"
    dataset_file.write_text("path: .\ntrain: images\nval: images\n", encoding="utf-8")

    with client:
        res_trainer = client.post(
            "/api/v1/training/jobs",
            json={"model": "dummy", "task": "detect", "dataset": str(dataset_file), "device": "cpu"},
            headers={"Authorization": f"Bearer {trainer_access}"},
        )
        assert res_trainer.status_code == 202

        res_readonly_forbidden = client.post(
            "/api/v1/training/jobs",
            json={"model": "dummy", "task": "detect", "dataset": str(dataset_file), "device": "cpu"},
            headers={"Authorization": f"Bearer {readonly_access}"},
        )
        assert res_readonly_forbidden.status_code == 403

        res_readonly_view = client.get(
            "/api/v1/training/jobs",
            headers={"Authorization": f"Bearer {readonly_access}"},
        )
        assert res_readonly_view.status_code == 200


def test_api_key_auth_revocation_and_user_state_take_effect_immediately(tmp_path, monkeypatch) -> None:
    registry = PluginRegistry()
    registry.clear()
    registry.register(_DummyPlugin())

    # Patch celery enqueue to avoid broker dependency.
    import app.tasks.training_tasks as tasks_mod

    monkeypatch.setattr(tasks_mod.train_task, "delay", lambda **kwargs: _DummyAsyncResult("task-123"))

    client = _make_app(tmp_path)
    settings = client.app.state.settings
    admin = asyncio.run(
        register_user(settings, username="admin", email="admin@example.com", password="pw123456", role="admin")
    )
    trainer = asyncio.run(
        register_user(settings, username="trainer", email="t@example.com", password="pw123456", role="trainer")
    )

    admin_access, _ = create_token_pair(settings, user_id=admin.id)
    trainer_access, _ = create_token_pair(settings, user_id=trainer.id)

    dataset_file = tmp_path / "data.yaml"
    dataset_file.write_text("path: .\ntrain: images\nval: images\n", encoding="utf-8")

    with client:
        # generate API key for trainer
        res_key = client.post(
            "/api/v1/auth/api-keys",
            json={"user_id": trainer.id},
            headers={"Authorization": f"Bearer {admin_access}"},
        )
        api_key = res_key.json()["api_key"]

        # API key acts as trainer role
        res_create = client.post(
            "/api/v1/training/jobs",
            json={"model": "dummy", "task": "detect", "dataset": str(dataset_file), "device": "cpu"},
            headers={"Authorization": f"ApiKey {api_key}"},
        )
        assert res_create.status_code == 202

        # Revoke key immediately blocks access
        res_revoke = client.delete(
            f"/api/v1/auth/api-keys/{api_key}",
            headers={"Authorization": f"Bearer {admin_access}"},
        )
        assert res_revoke.status_code == 200
        assert res_revoke.json()["revoked"] is True

        res_after_revoke = client.get(
            "/api/v1/training/jobs",
            headers={"Authorization": f"ApiKey {api_key}"},
        )
        assert res_after_revoke.status_code == 401

        # Deactivate user invalidates existing tokens immediately
        res_me_ok = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {trainer_access}"})
        assert res_me_ok.status_code == 200
        asyncio.run(set_user_active(settings, user_id=trainer.id, is_active=False))
        res_me_blocked = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {trainer_access}"})
        assert res_me_blocked.status_code == 401

        # Role changes take effect immediately (token stays same)
        asyncio.run(set_user_active(settings, user_id=trainer.id, is_active=True))
        asyncio.run(set_user_role(settings, user_id=trainer.id, role="readonly"))
        res_train_forbidden = client.post(
            "/api/v1/training/jobs",
            json={"model": "dummy", "task": "detect", "dataset": str(dataset_file), "device": "cpu"},
            headers={"Authorization": f"Bearer {trainer_access}"},
        )
        assert res_train_forbidden.status_code == 403
