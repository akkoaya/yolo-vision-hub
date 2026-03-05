# YOLO26 Vision Hub

[中文说明](README.zh-CN.md)

Greenfield project: FastAPI backend + Gradio UI for training, exporting, and running inference on YOLO26 and other vision models.

## Docker (CPU)

1. Copy `.env.example` to `.env` (optional, defaults are provided in compose).
2. Start stack (FastAPI + Gradio UI, Postgres, Redis, Nginx):

   `docker compose -f docker/docker-compose.yml up --build`

3. Open `http://localhost:8080/` (Nginx) or `http://localhost:7860/` (direct app).
   - If `8080` is already in use, set `NGINX_PORT` (e.g. `NGINX_PORT=8081` via `.env`).

### Build images

- CPU: `docker build -f docker/Dockerfile -t vision-hub:cpu .`
- GPU: `docker build -f docker/Dockerfile.gpu -t vision-hub:gpu .`

## Local development

Prereqs: Python 3.10+, Docker (for Postgres/Redis).

### 1) Create venv + install

- Windows (PowerShell):
  - `py -3.10 -m venv .venv`
  - `.\.venv\Scripts\Activate.ps1`
- Linux/macOS:
  - `python3.10 -m venv .venv`
  - `source .venv/bin/activate`

Install editable + dev extras:

- `python -m pip install -U pip`
- `python -m pip install -e ".[fastapi,gradio,redis,sqlalchemy,celery,alembic,dev]"`

Optional (training/inference + tracking):

- `python -m pip install -e ".[ultralytics,torch,swanlab]"`

### 2) Start Postgres + Redis

- `docker compose -f docker/docker-compose.yml up -d postgres redis`

### 3) Configure env vars + migrate DB

Create a local `.env` (see `.env.example`) or set env vars, e.g. (PowerShell):

- `$env:ENVIRONMENT = "development"`
- `$env:DATABASE_URL = "postgresql+asyncpg://postgres:postgres@localhost:5432/vision_hub"`
- `$env:REDIS_URL = "redis://localhost:6379/0"`

Run migrations:

- `alembic upgrade head`

### 4) Run app (hot reload)

- `uvicorn app.main:create_app --factory --reload --host 0.0.0.0 --port 7860`

URLs:

- UI: `http://localhost:7860/`
- API docs: `http://localhost:7860/docs`
- Health: `http://localhost:7860/health`

### 5) Run Celery worker (optional, for async jobs)

- Windows: `celery -A app.tasks.celery_app:celery_app worker -l info --pool=solo`
- Linux/macOS: `celery -A app.tasks.celery_app:celery_app worker -l info`
