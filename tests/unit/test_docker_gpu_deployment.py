from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_COMPOSE = REPO_ROOT / "docker" / "docker-compose.yml"
GPU_COMPOSE = REPO_ROOT / "docker" / "docker-compose.gpu.yml"
GPU_DOCKERFILE = REPO_ROOT / "docker" / "Dockerfile.gpu"
NGINX_DEFAULT_CONF = REPO_ROOT / "docker" / "nginx" / "default.conf"
README = REPO_ROOT / "README.md"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_base_compose_includes_celery_worker_service() -> None:
    text = _read(BASE_COMPOSE)

    assert "\n  worker:\n" in text
    assert "celery -A app.tasks.celery_app:celery_app worker -l info" in text


def test_gpu_compose_override_uses_gpu_image_and_training_extras() -> None:
    text = _read(GPU_COMPOSE)

    assert "dockerfile: docker/Dockerfile.gpu" in text
    assert "gpus:" in text
    assert "driver: nvidia" in text
    assert "count: all" in text
    assert "ultralytics" in text
    assert "torch" in text


def test_gpu_dockerfile_accepts_extra_index_for_cuda_torch_wheels() -> None:
    text = _read(GPU_DOCKERFILE)

    assert "ARG PIP_EXTRA_INDEX_URL" in text
    assert "PIP_EXTRA_INDEX_URL" in text


def test_nginx_preserves_host_port_when_proxying_gradio() -> None:
    text = _read(NGINX_DEFAULT_CONF)

    assert "proxy_set_header Host $http_host;" in text


def test_readme_gpu_flow_uses_gpu_compose_override_and_mentions_worker() -> None:
    text = _read(README)

    assert "docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml up --build" in text
    assert "Celery worker" in text
