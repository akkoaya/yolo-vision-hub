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
