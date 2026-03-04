from __future__ import annotations

from celery import Celery

from app.config import get_settings


def create_celery_app() -> Celery:
    settings = get_settings()
    broker_url = settings.redis_url

    app = Celery("vision_hub", broker=broker_url, backend=broker_url, include=["app.tasks.training_tasks"])
    app.conf.update(
        task_track_started=True,
        task_acks_late=True,
        worker_prefetch_multiplier=1,
        broker_connection_retry_on_startup=True,
        result_extended=True,
    )
    return app


celery_app = create_celery_app()

