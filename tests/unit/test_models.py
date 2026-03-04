from __future__ import annotations

import asyncio

import pytest
from sqlalchemy.exc import IntegrityError

from app.models import AuditLog, Experiment, ExportRecord, Project, User
from app.models.base import Base
from app.models.db import create_engine, create_session_maker


def test_models_create_tables_and_enforce_fks(tmp_path) -> None:
    async def _run() -> None:
        db_path = tmp_path / "test.db"
        engine = create_engine(f"sqlite+aiosqlite:///{db_path}")

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        session_maker = create_session_maker(engine)

        async with session_maker() as session:
            user = User(username="u1", email="u1@example.com", hashed_password="x", role="admin")
            session.add(user)
            await session.flush()

            project = Project(name="p1", owner_id=user.id, status="active")
            session.add(project)
            await session.flush()

            experiment = Experiment(project_id=project.id, model_name="yolo26-n", task_type="detect")
            session.add(experiment)
            await session.flush()

            export = ExportRecord(
                experiment_id=experiment.id,
                format="onnx",
                file_path=str(tmp_path / "model.onnx"),
                file_size=123,
                export_params_json={},
            )
            session.add(export)

            audit = AuditLog(user_id=user.id, action_type="seed", details_json={"ok": True})
            session.add(audit)

            await session.commit()

        async with session_maker() as session:
            bad_project = Project(name="bad", owner_id=99999, status="active")
            session.add(bad_project)
            with pytest.raises(IntegrityError):
                await session.commit()
            await session.rollback()

        await engine.dispose()

    asyncio.run(_run())

