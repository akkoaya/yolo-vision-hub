from __future__ import annotations

import asyncio

from app.config import Settings
from app.ui.pages.experiments import load_experiments


def test_load_experiments_applies_status_filter(monkeypatch) -> None:
    async def _fake_list_experiments(settings, **kwargs):  # type: ignore[no-untyped-def]
        assert kwargs["status"] == "completed"
        return {
            "items": [
                {
                    "experiment_id": 1,
                    "project_id": 2,
                    "model": "m",
                    "task": "detect",
                    "status": "completed",
                    "created_at": "now",
                    "updated_at": "now",
                    "metrics": {"mAP": 0.5},
                }
            ],
            "total": 1,
        }

    import app.services.project_service as proj_mod

    monkeypatch.setattr(proj_mod, "list_experiments", _fake_list_experiments)

    settings = Settings(_env_file=())
    rows, info = asyncio.run(
        load_experiments(
            settings,
            owner_id=123,
            project_id=None,
            status="completed",
            model=None,
            task=None,
            metric_sort_key=None,
            sort_order="desc",
        )
    )
    assert info["total"] == 1
    assert rows[0][0] == 1
    assert "mAP" in rows[0][7]

