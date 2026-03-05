from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.services.auth_service import create_token_pair, register_user
import app.main as main


def _make_app(tmp_path: Path) -> TestClient:
    db_path = tmp_path / "proj.db"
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


def test_create_list_archive_project_flow(tmp_path) -> None:
    client = _make_app(tmp_path)
    settings = client.app.state.settings
    headers = _auth_headers(settings, role="trainer")

    with client:
        res = client.post("/api/v1/projects", json={"name": "p1", "description": "d"}, headers=headers)
        assert res.status_code == 201
        body = res.json()
        assert body["name"] == "p1"
        assert body["status"] == "active"
        project_id = int(body["project_id"])

        res_list = client.get("/api/v1/projects", headers=headers)
        assert res_list.status_code == 200
        items = res_list.json()["items"]
        assert any(int(it["project_id"]) == project_id for it in items)

        res_archive = client.post(f"/api/v1/projects/{project_id}/archive", headers=headers)
        assert res_archive.status_code == 200
        assert res_archive.json()["status"] == "archived"

        res_list2 = client.get("/api/v1/projects", headers=headers)
        assert res_list2.status_code == 200
        assert all(int(it["project_id"]) != project_id for it in res_list2.json()["items"])

        res_list3 = client.get("/api/v1/projects?include_archived=true", headers=headers)
        assert res_list3.status_code == 200
        assert any(int(it["project_id"]) == project_id for it in res_list3.json()["items"])


def test_readonly_cannot_create_or_archive(tmp_path) -> None:
    client = _make_app(tmp_path)
    settings = client.app.state.settings
    headers = _auth_headers(settings, role="readonly")

    with client:
        res = client.post("/api/v1/projects", json={"name": "p1"}, headers=headers)
        assert res.status_code == 403
