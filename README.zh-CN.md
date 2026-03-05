# YOLO26 Vision Hub

[English](README.md) | [中文](README.zh-CN.md)

YOLO26 Vision Hub 是一个基于 **FastAPI 后端** + **Gradio UI** 的视觉训练平台，用于训练、导出和推理 YOLO26 以及其它视觉模型。

## 使用 Docker（推荐）

### 1) 启动（CPU）

1. （可选）复制 `.env.example` 为 `.env` 并按需修改（`.env` 已在 `.gitignore` 中忽略）。
2. 启动完整栈（app + Postgres + Redis + Nginx）：

   `docker compose -f docker/docker-compose.yml up --build`

3. 访问：
   - 通过 Nginx：`http://localhost:8080/`
   - 直连应用：`http://localhost:7860/`

> 如果 `8080` 端口已被占用，可设置 `NGINX_PORT`（例如在 `.env` 中写 `NGINX_PORT=8081`）。

### 2) 构建镜像（CPU / GPU）

- CPU：`docker build -f docker/Dockerfile -t vision-hub:cpu .`
- GPU：`docker build -f docker/Dockerfile.gpu -t vision-hub:gpu .`

GPU 镜像基于 NVIDIA CUDA 运行时镜像；实际使用 GPU 需要主机已安装 NVIDIA 驱动与 NVIDIA Container Toolkit，并用类似 `--gpus all` 的方式启动容器。

### 3) 常用排查

- 健康检查：`/health`（例如 `http://localhost:7860/health` 或 `http://localhost:8080/health`）。
- FastAPI 接口文档：`/docs`（例如 `http://localhost:7860/docs`）。
- 数据持久化：
  - Postgres/Redis 使用 compose volumes（`postgres_data`/`redis_data`）
  - `./data`、`./logs`、`./runs` 会挂载到容器内用于保存数据/日志/训练输出
- 生产环境建议显式设置 `JWT_SECRET`，否则服务重启会生成新密钥导致会话失效。

## 配置说明（环境变量）

所有可配置项见 `.env.example`，常见项包括：

- `DATABASE_URL`：数据库连接串（默认 Postgres + asyncpg）
- `REDIS_URL`：Redis 连接串（Celery broker/backend、实时日志/指标依赖）
- `CORS_ORIGINS`：CORS 白名单（逗号分隔或 JSON 数组字符串）
- `JWT_SECRET`：JWT 密钥（生产环境必配）
- `SWANLAB_*`：实验记录（SwanLab）相关配置
- `LOG_*`：日志级别与滚动文件配置

