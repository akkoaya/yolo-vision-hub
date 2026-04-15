from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from typing import Any

from sqlalchemy import func, select

from app.config import Settings
from app.core.device import DeviceManager
from app.models import Experiment, Project, User
from app.models.base import Base
from app.models.db import create_engine, create_session_maker
from app.plugins import PluginNotFoundError, PluginRegistry


@dataclass(frozen=True)
class TrainingJob:
    job_id: int
    task_id: str
    status: str


_GENERATED_DATASET_YAML_NAMES = (".vision_hub.data.yaml", ".vision_hub.data.yml")
_GENERATED_ULTRALYTICS_VIEW_DIR = ".vision_hub_ultralytics"


def _is_ultralytics_plugin(plugin: BaseException | Any) -> bool:
    module_name = getattr(plugin.__class__, "__module__", "")
    return str(module_name).startswith("app.plugins.ultralytics_plugin")


def _find_dataset_yaml(root: Path) -> Path | None:
    for name in ("data.yaml", "data.yml"):
        candidate = root / name
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _find_generated_dataset_yaml(root: Path) -> Path | None:
    for name in _GENERATED_DATASET_YAML_NAMES:
        candidate = root / name
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _load_coco_class_names(root: Path) -> list[str] | None:
    coco_dir = root / "annotations" / "COCO_CV" / "Annotations"
    for name in ("train.json", "val.json", "test.json"):
        candidate = coco_dir / name
        if not candidate.exists() or not candidate.is_file():
            continue

        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:
            continue

        categories = data.get("categories")
        if not isinstance(categories, list):
            continue

        indexed: dict[int, str] = {}
        for item in categories:
            if not isinstance(item, dict):
                continue
            try:
                class_id = int(item.get("id"))
            except Exception:
                continue
            if class_id < 0:
                continue
            indexed[class_id] = str(item.get("name") or class_id)

        if indexed:
            max_id = max(indexed)
            return [indexed.get(idx, str(idx)) for idx in range(max_id + 1)]

    return None


def _infer_class_names_from_yolo_labels(labels_dir: Path) -> list[str] | None:
    max_class_id = -1

    for label_path in labels_dir.glob("*.txt"):
        try:
            lines = label_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            continue

        for line in lines:
            parts = line.split()
            if not parts:
                continue
            try:
                class_id = int(float(parts[0]))
            except Exception:
                continue
            max_class_id = max(max_class_id, class_id)

    if max_class_id < 0:
        return None

    return [f"class_{idx}" for idx in range(max_class_id + 1)]


def _write_generated_dataset_yaml(
    root: Path,
    *,
    train: str,
    val: str,
    test: str | None,
    class_names: list[str],
) -> Path:
    yaml_path = root / _GENERATED_DATASET_YAML_NAMES[0]
    lines = [
        f'path: "{root.resolve().as_posix()}"',
        f"train: {train}",
        f"val: {val}",
    ]
    if test:
        lines.append(f"test: {test}")
    lines.append("names:")
    lines.extend(f"  {idx}: {name}" for idx, name in enumerate(class_names))
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def _resolve_known_layout_image_path(raw_path: str, *, root: Path, split_file: Path) -> Path:
    entry = raw_path.strip()
    if not entry:
        raise ValueError(f"Empty image entry in split file: {split_file}")

    candidate = Path(entry)
    if candidate.is_absolute():
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved
        raise ValueError(f"Image path listed in split file does not exist: {entry}")

    normalized = entry.replace("\\", "/")
    candidates: list[Path] = []
    if normalized.startswith("./"):
        rel = Path(normalized[2:])
        candidates.extend([root / rel, split_file.parent / rel])
    else:
        rel = Path(normalized)
        candidates.extend([root / rel, split_file.parent / rel])

    for option in candidates:
        resolved = option.resolve()
        if resolved.exists():
            return resolved

    raise ValueError(f"Image path listed in split file does not exist: {entry}")


def _write_generated_split_file(root: Path, *, split_file: Path, output_dir: Path) -> Path:
    entries = [
        _resolve_known_layout_image_path(line, root=root, split_file=split_file).as_posix()
        for line in split_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip()
    ]
    if not entries:
        raise ValueError(f"Split file is empty: {split_file}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / split_file.name
    output_path.write_text("\n".join(entries) + "\n", encoding="utf-8")
    return output_path


def _ensure_ultralytics_labels_view(root: Path, *, source: Path) -> Path:
    dest = root / "labels"
    if dest.exists():
        if dest.is_dir():
            return dest
        raise ValueError(f"Expected labels directory but found a file: {dest}")

    source_resolved = source.resolve()
    try:
        dest.symlink_to(source_resolved, target_is_directory=True)
        return dest
    except Exception:
        shutil.copytree(source_resolved, dest)
        return dest


def _generate_ultralytics_yaml_for_known_layout(root: Path) -> Path | None:
    images_dir = root / "images"
    yolo_dir = root / "annotations" / "YOLO_CV"
    labels_dir = yolo_dir / "labels"
    train_txt = yolo_dir / "train.txt"
    val_txt = yolo_dir / "val.txt"
    test_txt = yolo_dir / "test.txt"

    if not images_dir.is_dir():
        return None
    if not labels_dir.is_dir():
        return None
    if not train_txt.is_file() or not val_txt.is_file():
        return None

    class_names = _load_coco_class_names(root) or _infer_class_names_from_yolo_labels(labels_dir)
    if not class_names:
        return None

    _ensure_ultralytics_labels_view(root, source=labels_dir)
    generated_view_dir = root / _GENERATED_ULTRALYTICS_VIEW_DIR
    train_generated = _write_generated_split_file(root, split_file=train_txt, output_dir=generated_view_dir)
    val_generated = _write_generated_split_file(root, split_file=val_txt, output_dir=generated_view_dir)
    test_generated = (
        _write_generated_split_file(root, split_file=test_txt, output_dir=generated_view_dir) if test_txt.is_file() else None
    )

    return _write_generated_dataset_yaml(
        root,
        train=(Path(_GENERATED_ULTRALYTICS_VIEW_DIR) / train_generated.name).as_posix(),
        val=(Path(_GENERATED_ULTRALYTICS_VIEW_DIR) / val_generated.name).as_posix(),
        test=(Path(_GENERATED_ULTRALYTICS_VIEW_DIR) / test_generated.name).as_posix() if test_generated else None,
        class_names=class_names,
    )


def resolve_training_dataset_path(dataset: str, *, plugin: Any) -> str:
    dataset_path = str(dataset or "").strip()
    if not dataset_path:
        raise ValueError("Dataset path is required")

    path = Path(dataset_path)
    if not path.exists():
        raise ValueError(f"Dataset path not found: {dataset}")

    if path.is_file():
        return str(path)

    if not path.is_dir():
        raise ValueError(f"Dataset path is not a file or directory: {dataset}")

    if not _is_ultralytics_plugin(plugin):
        return str(path)

    candidates = [path]
    if path.name.lower() == "images":
        candidates.append(path.parent)

    for root in candidates:
        yaml_path = _find_dataset_yaml(root)
        if yaml_path is not None:
            return str(yaml_path)

        generated_yaml = _generate_ultralytics_yaml_for_known_layout(root)
        if generated_yaml is not None:
            return str(generated_yaml)

        generated_yaml = _find_generated_dataset_yaml(root)
        if generated_yaml is not None:
            return str(generated_yaml)

    raise ValueError(
        f"Ultralytics training requires data.yaml. Provide the yaml file directly or a dataset root containing it: {dataset}"
    )


async def _ensure_schema(settings: Settings) -> None:
    engine = create_engine(settings.database_url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await engine.dispose()


async def _ensure_default_project_id(settings: Settings) -> int:
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        user = await session.scalar(select(User).where(User.username == "system"))
        if user is None:
            user = User(
                username="system",
                email="system@example.com",
                hashed_password="!",
                role="admin",
                is_active=False,
                api_keys=[],
            )
            session.add(user)
            await session.flush()

        project = await session.scalar(
            select(Project).where(Project.owner_id == user.id, Project.name == "default")
        )
        if project is None:
            project = Project(name="default", owner_id=user.id, status="active")
            session.add(project)
            await session.flush()

        await session.commit()
        project_id = int(project.id)

    await engine.dispose()
    return project_id


async def create_training_job(
    settings: Settings,
    *,
    model: str,
    task: str,
    dataset: str,
    device: str,
    params: dict[str, Any] | None = None,
    swanlab: dict[str, Any] | None = None,
) -> TrainingJob:
    params = params or {}

    try:
        plugin = PluginRegistry().get_by_model(model)
    except PluginNotFoundError as e:
        raise ValueError(str(e)) from e

    dataset = resolve_training_dataset_path(dataset, plugin=plugin)

    DeviceManager().select_device(device)

    await _ensure_schema(settings)
    project_id = await _ensure_default_project_id(settings)

    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        exp = Experiment(
            project_id=project_id,
            model_name=model,
            task_type=task,
            config_json={"dataset": dataset, "device": device, "params": params, "swanlab": swanlab or {}},
            metrics_json={},
            status="queued",
        )
        session.add(exp)
        await session.flush()
        job_id = int(exp.id)

        train_params = {"project": params.get("project", "runs"), "name": params.get("name", f"exp_{job_id}")}
        merged_params = {**params, **train_params}
        exp.config_json = {**dict(exp.config_json or {}), "params": merged_params}
        await session.commit()

        from app.tasks.training_tasks import train_task

        async_result = train_task.delay(
            experiment_id=job_id,
            model=model,
            data=dataset,
            task=task,
            device=device,
            params=merged_params,
            swanlab=swanlab or {"mode": "disabled"},
        )
        task_id = str(async_result.id)
        exp.config_json = {**dict(exp.config_json or {}), "celery_task_id": task_id}
        await session.commit()

    await engine.dispose()
    return TrainingJob(job_id=job_id, task_id=task_id, status="queued")


async def get_job(settings: Settings, job_id: int) -> dict[str, Any]:
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        exp = await session.get(Experiment, job_id)
        if exp is None:
            raise ValueError(f"Job {job_id} not found")
        payload = {
            "job_id": int(exp.id),
            "status": exp.status,
            "model": exp.model_name,
            "task": exp.task_type,
            "config": exp.config_json,
            "created_at": exp.created_at.isoformat() if exp.created_at else None,
        }
    await engine.dispose()
    return payload


async def list_jobs(settings: Settings, *, page: int = 1, page_size: int = 20) -> dict[str, Any]:
    page = max(1, int(page))
    page_size = max(1, min(100, int(page_size)))
    offset = (page - 1) * page_size

    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        total = await session.scalar(select(func.count(Experiment.id)))
        rows = (
            await session.execute(
                select(Experiment).order_by(Experiment.created_at.desc()).offset(offset).limit(page_size)
            )
        ).scalars().all()

        items = [
            {
                "job_id": int(e.id),
                "status": e.status,
                "model": e.model_name,
                "task": e.task_type,
                "task_id": (e.config_json or {}).get("celery_task_id"),
            }
            for e in rows
        ]
    await engine.dispose()

    return {"items": items, "page": page, "page_size": page_size, "total": int(total or 0)}


async def cancel_job(settings: Settings, *, job_id: int) -> dict[str, Any]:
    # Idempotent: always enqueue/record cancellation request.
    from app.tasks.training_tasks import cancel_train_task

    cancel_train_task.delay(experiment_id=job_id)
    return {"job_id": job_id, "status": "cancelling"}


async def resume_job(settings: Settings, *, job_id: int) -> dict[str, Any]:
    engine = create_engine(settings.database_url)
    session_maker = create_session_maker(engine)
    async with session_maker() as session:
        exp = await session.get(Experiment, job_id)
        if exp is None:
            raise ValueError(f"Job {job_id} not found")
        cfg = exp.config_json or {}
        dataset = cfg.get("dataset")
        device = cfg.get("device", "cpu")
        params = cfg.get("params", {})
        swanlab = cfg.get("swanlab", {"mode": "disabled"})

        from app.tasks.training_tasks import train_task

        async_result = train_task.delay(
            experiment_id=job_id,
            model=exp.model_name,
            data=str(dataset),
            task=exp.task_type,
            device=str(device),
            params=dict(params),
            swanlab=dict(swanlab),
            resume=True,
        )
        task_id = str(async_result.id)
        exp.config_json["celery_task_id"] = task_id
        await session.commit()

    await engine.dispose()
    return {"job_id": job_id, "task_id": task_id, "status": "queued"}
