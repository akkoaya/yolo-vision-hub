from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.services.auth_service import create_token_pair, register_user
import app.main as main


def _make_app(tmp_path: Path) -> TestClient:
    db_path = tmp_path / "audit.db"
    settings = Settings(
        _env_file=(),
        database_url=f"sqlite+aiosqlite:///{db_path}",
        redis_url="redis://localhost:6379/0",
        bcrypt_rounds=4,
    )
    app = main.create_app(settings=settings, mount_ui=False)
    return TestClient(app)


def _auth_headers(settings: Settings, *, role: str) -> dict[str, str]:
    user = asyncio.run(
        register_user(
            settings,
            username=f"u-{role}",
            email=f"{role}@example.com",
            password="pw123456",
            role=role,
        )
    )
    access, _refresh = create_token_pair(settings, user_id=user.id)
    return {"Authorization": f"Bearer {access}"}


def test_project_actions_are_written_to_audit_log(tmp_path) -> None:
    client = _make_app(tmp_path)
    settings = client.app.state.settings
    trainer_headers = _auth_headers(settings, role="trainer")
    admin_headers = _auth_headers(settings, role="admin")

    with client:
        res = client.post("/api/v1/projects", json={"name": "p1"}, headers=trainer_headers)
        assert res.status_code == 201
        project_id = int(res.json()["project_id"])

        res_archive = client.post(f"/api/v1/projects/{project_id}/archive", headers=trainer_headers)
        assert res_archive.status_code == 200

        logs_res = client.get("/api/v1/audit-logs?page=1&page_size=50", headers=admin_headers)
        assert logs_res.status_code == 200
        items = logs_res.json()["items"]
        action_types = {it.get("action_type") for it in items}
        assert "project.create" in action_types
        assert "project.archive" in action_types

