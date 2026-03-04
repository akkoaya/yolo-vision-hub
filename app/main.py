from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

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

    with gr.Blocks(title="YOLO26 Vision Hub", analytics_enabled=False) as demo:
        gr.Markdown("# YOLO26 Vision Hub\n\nUI is not initialized yet.")

    return gr.mount_gradio_app(app, demo, path="/ui")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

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

    app.include_router(api_router)
    app = mount_gradio(app)
    return app


app = create_app()
