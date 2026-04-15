from __future__ import annotations

import asyncio
import json
from pathlib import Path

from app.config import Settings
from app.plugins import BaseTrainerPlugin, PluginRegistry
from app.services.training_service import create_training_job, resolve_training_dataset_path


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


class _UltralyticsLikePlugin(_DummyPlugin):
    pass


_UltralyticsLikePlugin.__module__ = "app.plugins.ultralytics_plugin"


def _make_fasdd_like_dataset(tmp_path: Path) -> Path:
    dataset_root = tmp_path / "FASDD_CV"
    images_dir = dataset_root / "images"
    yolo_dir = dataset_root / "annotations" / "YOLO_CV"
    labels_dir = yolo_dir / "labels"
    coco_dir = dataset_root / "annotations" / "COCO_CV" / "Annotations"

    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    coco_dir.mkdir(parents=True)

    for name in ("sample_a.jpg", "sample_b.jpg"):
        (images_dir / name).write_bytes(b"img")

    (labels_dir / "sample_a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (labels_dir / "sample_b.txt").write_text("1 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    split_lines = "./images/sample_a.jpg\n./images/sample_b.jpg\n"
    for split_name in ("train.txt", "val.txt", "test.txt"):
        (yolo_dir / split_name).write_text(split_lines, encoding="utf-8")

    coco_payload = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 0, "name": "fire"},
            {"id": 1, "name": "smoke"},
        ],
    }
    for split_name in ("train.json", "val.json", "test.json"):
        (coco_dir / split_name).write_text(json.dumps(coco_payload), encoding="utf-8")

    return dataset_root


def test_resolve_training_dataset_path_uses_parent_yaml_for_ultralytics_images_dir(tmp_path: Path) -> None:
    dataset_root = tmp_path / "FASDD_CV"
    images_dir = dataset_root / "images"
    images_dir.mkdir(parents=True)
    data_yaml = dataset_root / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\n", encoding="utf-8")

    resolved = resolve_training_dataset_path(str(images_dir), plugin=_UltralyticsLikePlugin())

    assert resolved == str(data_yaml)


def test_resolve_training_dataset_path_rejects_ultralytics_directory_without_yaml(tmp_path: Path) -> None:
    dataset_root = tmp_path / "FASDD_CV"
    images_dir = dataset_root / "images"
    images_dir.mkdir(parents=True)

    try:
        resolve_training_dataset_path(str(images_dir), plugin=_UltralyticsLikePlugin())
    except ValueError as e:
        assert "data.yaml" in str(e)
    else:
        raise AssertionError("Expected ValueError when YOLO dataset directory has no data.yaml")


def test_resolve_training_dataset_path_generates_yaml_for_fasdd_like_root(tmp_path: Path) -> None:
    dataset_root = _make_fasdd_like_dataset(tmp_path)

    resolved = resolve_training_dataset_path(str(dataset_root), plugin=_UltralyticsLikePlugin())

    resolved_path = Path(resolved)
    assert resolved_path.exists()
    assert resolved_path.parent == dataset_root

    yaml_text = resolved_path.read_text(encoding="utf-8")
    assert f'path: "{dataset_root.resolve().as_posix()}"' in yaml_text
    assert "train: .vision_hub_ultralytics/train.txt" in yaml_text
    assert "val: .vision_hub_ultralytics/val.txt" in yaml_text
    assert "test: .vision_hub_ultralytics/test.txt" in yaml_text
    assert "0: fire" in yaml_text
    assert "1: smoke" in yaml_text

    split_dir = dataset_root / ".vision_hub_ultralytics"
    train_lines = (split_dir / "train.txt").read_text(encoding="utf-8").splitlines()
    assert train_lines == [
        (dataset_root / "images" / "sample_a.jpg").resolve().as_posix(),
        (dataset_root / "images" / "sample_b.jpg").resolve().as_posix(),
    ]

    mirrored_label = dataset_root / "labels" / "sample_a.txt"
    assert mirrored_label.exists()
    assert mirrored_label.read_text(encoding="utf-8") == "0 0.5 0.5 0.2 0.2\n"


def test_resolve_training_dataset_path_generates_yaml_for_fasdd_like_images_dir(tmp_path: Path) -> None:
    dataset_root = _make_fasdd_like_dataset(tmp_path)

    resolved = resolve_training_dataset_path(str(dataset_root / "images"), plugin=_UltralyticsLikePlugin())

    resolved_path = Path(resolved)
    assert resolved_path.exists()
    assert resolved_path.parent == dataset_root
    assert ".vision_hub_ultralytics/train.txt" in resolved_path.read_text(encoding="utf-8")


def test_create_training_job_commits_before_enqueue(tmp_path: Path, monkeypatch) -> None:
    registry = PluginRegistry()
    registry.clear()
    registry.register(_DummyPlugin())

    dataset_file = tmp_path / "data.yaml"
    dataset_file.write_text("path: .\ntrain: images\nval: images\n", encoding="utf-8")

    settings = Settings(
        _env_file=(),
        database_url="postgresql+asyncpg://postgres@localhost:5432/vision_hub",
        redis_url="redis://localhost:6379/0",
    )

    import app.services.training_service as service_mod
    import app.tasks.training_tasks as tasks_mod

    state = {"committed": False}

    class _FakeEngine:
        async def dispose(self) -> None:
            return None

    class _FakeSession:
        def __init__(self) -> None:
            self._experiment = None

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        def add(self, obj) -> None:
            if hasattr(obj, "model_name"):
                self._experiment = obj

        async def flush(self) -> None:
            if self._experiment is not None:
                self._experiment.id = 123

        async def commit(self) -> None:
            state["committed"] = True

    monkeypatch.setattr(service_mod, "_ensure_schema", lambda settings: asyncio.sleep(0))

    async def _fake_default_project_id(settings):  # type: ignore[no-untyped-def]
        return 1

    monkeypatch.setattr(service_mod, "_ensure_default_project_id", _fake_default_project_id)
    monkeypatch.setattr(service_mod, "create_engine", lambda _database_url: _FakeEngine())
    monkeypatch.setattr(service_mod, "create_session_maker", lambda _engine: _FakeSession)

    def _fake_delay(**kwargs):  # type: ignore[no-untyped-def]
        assert state["committed"] is True, "Training job must be committed before enqueueing celery task"
        return _DummyAsyncResult("task-123")

    monkeypatch.setattr(tasks_mod.train_task, "delay", _fake_delay)

    job = asyncio.run(
        create_training_job(
            settings,
            model="dummy",
            task="detect",
            dataset=str(dataset_file),
            device="cpu",
            params={},
            swanlab={"mode": "disabled"},
        )
    )

    assert job.job_id == 123
    assert job.task_id == "task-123"
