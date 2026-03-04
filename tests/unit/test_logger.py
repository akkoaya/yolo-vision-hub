from __future__ import annotations

import logging

from app.utils.logger import configure_logging


def _flush_handlers() -> None:
    root = logging.getLogger()
    for handler in root.handlers:
        try:
            handler.flush()
        except Exception:
            pass


def test_configure_logging_writes_to_file(tmp_path) -> None:
    log_path = tmp_path / "logs" / "app.log"
    configure_logging(force=True, log_level="INFO", log_file_path=log_path)

    logger = logging.getLogger("tests.logger")
    logger.info("hello-log")
    _flush_handlers()

    text = log_path.read_text(encoding="utf-8")
    assert "INFO" in text
    assert "tests.logger" in text
    assert "hello-log" in text


def test_configure_logging_env_level(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    log_path = tmp_path / "app.log"
    configure_logging(force=True, log_file_path=log_path)
    assert logging.getLogger().level == logging.DEBUG

