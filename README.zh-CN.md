# YOLO26 Vision Hub

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com)
[![Gradio](https://img.shields.io/badge/Gradio-5.0+-orange.svg)](https://www.gradio.app)

[English](README.md) | [中文](README.zh-CN.md)

基于 **FastAPI** + **Gradio** 构建的 Web 端 AI 模型训练与推理平台。通过浏览器即可完成 YOLO26 及其他视觉模型的训练、导出和推理。

## 特性

- **多模型支持** — 可扩展的插件架构，支持 YOLO26 (Ultralytics)、MMDetection、MMSegmentation 和 PaddleOCR
- **端到端工作流** — 数据集管理、模型训练、导出、推理一站式完成
- **实时监控** — 通过 WebSocket 实时推送训练日志和指标
- **实验追踪** — 内置 SwanLab 集成，支持实验对比与历史记录
- **双语界面** — 支持英文和简体中文 (i18n)
- **GPU 管理** — 自动 GPU 锁管理器，支持多任务调度
- **生产就绪** — Docker Compose 一键部署，包含 Nginx、PostgreSQL 和 Redis

## 架构

```
浏览器 (Gradio UI)
    │
    ▼
Nginx (反向代理)
    │
    ▼
FastAPI 应用
├── REST API (/api/v1/*)
├── WebSocket (/ws/training/{task_id})
└── Gradio UI (/)

后台服务:
├── Celery Workers (训练任务)
└── SwanLab (实验追踪)

数据存储:
├── PostgreSQL (用户、项目、实验)
└── Redis (任务队列、实时日志)
```

## 快速开始

### Docker 部署（推荐）

```bash
# 1. 克隆仓库
git clone https://github.com/<your-username>/yolo26-vision-hub.git
cd yolo26-vision-hub

# 2. （可选）配置环境变量
cp .env.example .env

# 3. 启动完整服务栈
docker compose -f docker/docker-compose.yml up --build
```

访问 `http://localhost:8080/`（Nginx）或 `http://localhost:7860/`（直连应用）。

> 如果 `8080` 端口被占用，在 `.env` 中设置 `NGINX_PORT=8081`。

#### GPU 支持

```bash
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml up --build
```

该命令会启动 Web 应用、Celery worker、PostgreSQL、Redis 和 Nginx，并为 GPU 镜像附带训练依赖（`ultralytics`、`torch`、`swanlab`）。

需要主机已安装 NVIDIA 驱动和 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)。如果需要切换 CUDA 轮子源，可在 `.env` 中覆盖 `TORCH_EXTRA_INDEX_URL`。

### 本地开发

**前置条件：** Python 3.10+、Docker（用于 PostgreSQL 和 Redis）

```bash
# 1. 创建虚拟环境
python3.10 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .\.venv\Scripts\Activate.ps1  # Windows PowerShell

# 2. 安装依赖
pip install -U pip
pip install -e ".[fastapi,gradio,redis,sqlalchemy,celery,alembic,dev]"

# 可选：训练/推理能力
pip install -e ".[ultralytics,torch,swanlab]"

# 3. 启动数据库
docker compose -f docker/docker-compose.yml up -d postgres redis

# 4. 运行数据库迁移
alembic upgrade head

# 5. 启动应用
uvicorn app.main:create_app --factory --reload --host 0.0.0.0 --port 7860
```

#### 启动 Celery Worker（可选，用于异步训练任务）

```bash
# Linux/macOS
celery -A app.tasks.celery_app:celery_app worker -l info

# Windows
celery -A app.tasks.celery_app:celery_app worker -l info --pool=solo
```

#### 常用地址

| 服务 | 地址 |
|------|------|
| Web 界面 | `http://localhost:7860/` |
| API 文档 (Swagger) | `http://localhost:7860/docs` |
| 健康检查 | `http://localhost:7860/health` |

## 配置

所有配置项通过环境变量设置，完整列表见 [`.env.example`](.env.example)。

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `DATABASE_URL` | `postgresql+asyncpg://...` | PostgreSQL 连接字符串 |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis 连接字符串 |
| `JWT_SECRET` | *（自动生成）* | JWT 签名密钥（生产环境必须显式设置） |
| `CORS_ORIGINS` | localhost 相关地址 | 允许的 CORS 来源 |
| `SWANLAB_MODE` | `disabled` | 实验追踪模式：`disabled` / `cloud` / `local` |
| `LOG_LEVEL` | `INFO` | 日志级别 |

## 技术栈

| 层级 | 技术 |
|------|------|
| 后端 | FastAPI, Uvicorn, Celery |
| 前端 | Gradio 5.0+ |
| 数据库 | PostgreSQL 16, SQLAlchemy 2.0 (async) |
| 缓存 / 消息队列 | Redis 7 |
| ML 框架 | Ultralytics (YOLO26), MMDetection, MMSegmentation, PaddleOCR |
| 实验追踪 | SwanLab |
| 认证 | JWT (python-jose) + Bcrypt |
| 数据库迁移 | Alembic |
| 容器化 | Docker, Docker Compose, Nginx |
| 开发工具 | Pytest, Ruff |

## 项目结构

```
.
├── app/
│   ├── api/v1/          # REST API 端点
│   ├── core/            # 推理引擎、设备管理
│   ├── models/          # SQLAlchemy ORM 模型
│   ├── services/        # 业务逻辑层
│   ├── tasks/           # Celery 异步 Worker
│   ├── plugins/         # 模型插件 (YOLO, MMDet, MMSeg, PaddleOCR)
│   ├── ui/              # Gradio 界面与页面
│   ├── utils/           # 日志、可视化工具
│   ├── config.py        # Pydantic 配置
│   └── main.py          # FastAPI 应用工厂
├── alembic/             # 数据库迁移
├── docker/              # Dockerfile 与 Compose
├── tests/               # 测试套件
├── .env.example         # 环境变量模板
├── pyproject.toml       # 项目元数据与依赖
└── LICENSE              # MIT 许可证
```

## 支持的模型

| 框架 | 模型 |
|------|------|
| Ultralytics | YOLO26（检测、分割、分类） |
| MMDetection | Faster R-CNN, SSD, FCOS |
| MMSegmentation | DeepLabV3+, SegFormer, UNet |
| PaddleOCR | 文字检测与识别 |

## 贡献

欢迎贡献代码！请按以下步骤操作：

1. Fork 本仓库
2. 创建功能分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m 'Add amazing feature'`)
4. 推送分支 (`git push origin feature/amazing-feature`)
5. 发起 Pull Request

提交前请确保代码通过 lint 检查：

```bash
ruff check .
ruff format --check .
```

## 许可证

本项目基于 MIT 许可证开源。详见 [LICENSE](LICENSE) 文件。
