from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.websockets import WebSocketDisconnect
from starlette.exceptions import HTTPException as StarletteHTTPException

import sys

from app.api.v1.router import api_router
from app.config import Settings, get_settings
from app.utils.logger import configure_logging


logger = logging.getLogger(__name__)


def _error_response(*, status_code: int, code: str, message: str, details: Any = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "details": details if details is not None else {}}},
    )


async def check_db(database_url: str) -> bool:
    try:
        from sqlalchemy import text
        from sqlalchemy.ext.asyncio import create_async_engine

        engine = create_async_engine(database_url, pool_pre_ping=True)

        async def _run() -> None:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))

        await asyncio.wait_for(_run(), timeout=2.0)
        return True
    except Exception:
        return False
    finally:
        try:
            await engine.dispose()  # type: ignore[name-defined]
        except Exception:
            pass


async def check_redis(redis_url: str) -> bool:
    client = None
    try:
        import redis.asyncio as redis

        client = redis.from_url(redis_url, socket_connect_timeout=1, socket_timeout=1)

        async def _run() -> None:
            await client.ping()

        await asyncio.wait_for(_run(), timeout=2.0)
        return True
    except Exception:
        return False
    finally:
        if client is not None:
            try:
                await client.close()
            except Exception:
                pass


def mount_gradio(app: FastAPI) -> FastAPI:
    try:
        import gradio as gr
    except Exception:
        logger.warning("Gradio is unavailable; skipping UI mount")
        return app

    from app.ui.app import create_gradio_app
    from app.ui.gradio_i18n import UI_I18N

    demo = create_gradio_app()

    return gr.mount_gradio_app(app, demo, path="/", i18n=UI_I18N)


def create_app(settings: Settings | None = None, *, mount_ui: bool | None = None) -> FastAPI:
    settings = settings or get_settings()
    if mount_ui is None:
        mount_ui = "pytest" not in sys.modules

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        logger.info("Starting app", extra={"environment": settings.environment})
        yield
        logger.info("Shutting down app")

    app = FastAPI(title="YOLO26 Vision Hub", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error_response(
            status_code=exc.status_code,
            code=f"HTTP_{exc.status_code}",
            message=str(exc.detail),
            details={"detail": exc.detail},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message="Request validation failed",
            details={"errors": exc.errors()},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception")
        return _error_response(
            status_code=500,
            code="INTERNAL_SERVER_ERROR",
            message="Internal server error",
            details={},
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        db_ok = await check_db(settings.database_url)
        redis_ok = await check_redis(settings.redis_url)
        return {
            "status": "ok",
            "db": "connected" if db_ok else "disconnected",
            "redis": "connected" if redis_ok else "disconnected",
        }

    @app.websocket("/ws/training/{task_id}")
    async def training_ws(websocket: WebSocket, task_id: str) -> None:
        await websocket.accept()

        import redis.asyncio as redis_async

        redis_client = redis_async.from_url(settings.redis_url)
        pubsub = redis_client.pubsub()
        log_channel = f"training:{task_id}:logs"
        metric_channel = f"training:{task_id}:metrics"
        history_key = f"{log_channel}:history"

        try:
            history = await redis_client.lrange(history_key, -200, -1)
            for item in history:
                if isinstance(item, (bytes, bytearray)):
                    item = item.decode("utf-8", errors="replace")
                await websocket.send_text(str(item))

            await pubsub.subscribe(log_channel, metric_channel)

            while True:
                pubsub_task = asyncio.create_task(
                    pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
                )
                recv_task = asyncio.create_task(websocket.receive())

                done, pending = await asyncio.wait(
                    {pubsub_task, recv_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in pending:
                    t.cancel()

                if recv_task in done:
                    msg = recv_task.result()
                    if msg.get("type") == "websocket.disconnect":
                        break

                if pubsub_task in done:
                    msg = pubsub_task.result()
                    if msg and msg.get("type") == "message":
                        data = msg.get("data")
                        if isinstance(data, (bytes, bytearray)):
                            data = data.decode("utf-8", errors="replace")
                        await websocket.send_text(str(data))
        except WebSocketDisconnect:
            pass
        finally:
            try:
                await pubsub.unsubscribe(log_channel, metric_channel)
            except Exception:
                pass
            try:
                await pubsub.close()
            except Exception:
                pass
            try:
                await redis_client.close()
            except Exception:
                pass

    app.include_router(api_router)
    if bool(mount_ui):
        app = mount_gradio(app)
    return app


app = create_app(mount_ui="pytest" not in sys.modules)
