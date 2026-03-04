from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

DEFAULT_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"


def _parse_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _resolve_level(level: str | int | None) -> int:
    if isinstance(level, int):
        return level
    if isinstance(level, str) and level.strip():
        name = level.strip().upper()
        return logging._nameToLevel.get(name, logging.INFO)
    return logging.INFO


def configure_logging(
    *,
    log_level: str | int | None = None,
    log_file_path: str | Path | None = None,
    max_bytes: int | None = None,
    backup_count: int | None = None,
    force: bool = False,
) -> None:
    """
    Configure structured logging with console + rotating file output.

    Env vars:
    - LOG_LEVEL (e.g. INFO/DEBUG)
    - LOG_FILE_PATH (default: logs/app.log)
    - LOG_MAX_BYTES (default: 10485760)
    - LOG_BACKUP_COUNT (default: 5)
    """

    root = logging.getLogger()
    if force:
        for handler in list(root.handlers):
            root.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

    level = _resolve_level(log_level or os.environ.get("LOG_LEVEL"))
    root.setLevel(level)

    formatter = logging.Formatter(DEFAULT_LOG_FORMAT, datefmt=DEFAULT_DATE_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    file_path = Path(log_file_path or os.environ.get("LOG_FILE_PATH", "logs/app.log"))
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        filename=str(file_path),
        maxBytes=max_bytes if max_bytes is not None else _parse_int(os.environ.get("LOG_MAX_BYTES"), 10 * 1024 * 1024),
        backupCount=backup_count
        if backup_count is not None
        else _parse_int(os.environ.get("LOG_BACKUP_COUNT"), 5),
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    root.addHandler(console_handler)
    root.addHandler(file_handler)


def get_logger(name: str | None = None) -> logging.Logger:
    return logging.getLogger(name)
