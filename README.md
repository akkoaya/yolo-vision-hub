# YOLO26 Vision Hub

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com)
[![Gradio](https://img.shields.io/badge/Gradio-5.0+-orange.svg)](https://www.gradio.app)

[English](README.md) | [中文](README.zh-CN.md)

A web-based AI model training and inference platform built with **FastAPI** + **Gradio**. Train, export, and run inference on YOLO26 and other computer vision models through an intuitive browser UI.

## Features

- **Multi-Model Support** — Extensible plugin architecture supporting YOLO26 (Ultralytics), MMDetection, MMSegmentation, and PaddleOCR
- **End-to-End Workflow** — Dataset management, model training, export, and inference in one platform
- **Real-Time Monitoring** — Live training logs and metrics streaming via WebSocket
- **Experiment Tracking** — Built-in SwanLab integration for experiment comparison and history
- **Bilingual UI** — English and Simplified Chinese interface with i18n support
- **GPU Management** — Automatic GPU lock manager for multi-job scheduling
- **Production Ready** — Docker Compose deployment with Nginx, PostgreSQL, and Redis

## Architecture

```
Browser (Gradio UI)
    │
    ▼
Nginx (reverse proxy)
    │
    ▼
FastAPI Application
├── REST API (/api/v1/*)
├── WebSocket (/ws/training/{task_id})
└── Gradio UI (/)

Background:
├── Celery Workers (training jobs)
└── SwanLab (experiment tracking)

Storage:
├── PostgreSQL (users, projects, experiments)
└── Redis (task queue, real-time logs)
```

## Quick Start

### Docker (Recommended)

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/yolo26-vision-hub.git
cd yolo26-vision-hub

# 2. (Optional) Configure environment
cp .env.example .env

# 3. Start the full stack
docker compose -f docker/docker-compose.yml up --build
```

Open `http://localhost:8080/` (Nginx) or `http://localhost:7860/` (direct).

> If port `8080` is in use, set `NGINX_PORT=8081` in `.env`.

#### GPU Support

```bash
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml up --build
```

This starts the web app, a Celery worker, PostgreSQL, Redis, and Nginx with the GPU image plus training extras (`ultralytics`, `torch`, `swanlab`).

Requires NVIDIA drivers and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) on the host. If you need a different CUDA wheel source, override `TORCH_EXTRA_INDEX_URL` in `.env`.

### Local Development

**Prerequisites:** Python 3.10+, Docker (for PostgreSQL and Redis)

```bash
# 1. Create virtual environment
python3.10 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .\.venv\Scripts\Activate.ps1  # Windows PowerShell

# 2. Install dependencies
pip install -U pip
pip install -e ".[fastapi,gradio,redis,sqlalchemy,celery,alembic,dev]"

# Optional: training/inference capabilities
pip install -e ".[ultralytics,torch,swanlab]"

# 3. Start databases
docker compose -f docker/docker-compose.yml up -d postgres redis

# 4. Run database migrations
alembic upgrade head

# 5. Start the application
uvicorn app.main:create_app --factory --reload --host 0.0.0.0 --port 7860
```

#### Start Celery Worker (optional, for async training jobs)

```bash
# Linux/macOS
celery -A app.tasks.celery_app:celery_app worker -l info

# Windows
celery -A app.tasks.celery_app:celery_app worker -l info --pool=solo
```

#### URLs

| Service | URL |
|---------|-----|
| Web UI | `http://localhost:7860/` |
| API Docs (Swagger) | `http://localhost:7860/docs` |
| Health Check | `http://localhost:7860/health` |

## Configuration

All settings are configured via environment variables. See [`.env.example`](.env.example) for the full list.

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `postgresql+asyncpg://...` | PostgreSQL connection string |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection string |
| `JWT_SECRET` | *(auto-generated)* | JWT signing key (set explicitly in production) |
| `CORS_ORIGINS` | localhost variants | Allowed CORS origins |
| `SWANLAB_MODE` | `disabled` | Experiment tracking: `disabled` / `cloud` / `local` |
| `LOG_LEVEL` | `INFO` | Logging level |

## Tech Stack

| Layer | Technology |
|-------|------------|
| Backend | FastAPI, Uvicorn, Celery |
| Frontend | Gradio 5.0+ |
| Database | PostgreSQL 16, SQLAlchemy 2.0 (async) |
| Cache / Broker | Redis 7 |
| ML Frameworks | Ultralytics (YOLO26), MMDetection, MMSegmentation, PaddleOCR |
| Experiment Tracking | SwanLab |
| Auth | JWT (python-jose) + Bcrypt |
| Migrations | Alembic |
| Containerization | Docker, Docker Compose, Nginx |
| Dev Tools | Pytest, Ruff |

## Project Structure

```
.
├── app/
│   ├── api/v1/          # REST API endpoints
│   ├── core/            # Inference engine, device management
│   ├── models/          # SQLAlchemy ORM models
│   ├── services/        # Business logic layer
│   ├── tasks/           # Celery async workers
│   ├── plugins/         # Model plugins (YOLO, MMDet, MMSeg, PaddleOCR)
│   ├── ui/              # Gradio interface & pages
│   ├── utils/           # Logging, visualization utilities
│   ├── config.py        # Pydantic settings
│   └── main.py          # FastAPI app factory
├── alembic/             # Database migrations
├── docker/              # Dockerfiles & Compose
├── tests/               # Test suite
├── .env.example         # Environment template
├── pyproject.toml       # Project metadata & dependencies
└── LICENSE              # MIT License
```

## Supported Models

| Framework | Models |
|-----------|--------|
| Ultralytics | YOLO26 (detection, segmentation, classification) |
| MMDetection | Faster R-CNN, SSD, FCOS |
| MMSegmentation | DeepLabV3+, SegFormer, UNet |
| PaddleOCR | Text detection & recognition |

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

Please make sure your code passes linting before submitting:

```bash
ruff check .
ruff format --check .
```

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
