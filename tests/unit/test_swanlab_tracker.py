from __future__ import annotations

import logging

import pytest

import app.core.swanlab_tracker as tracker_mod


class _FakeRun:
    def __init__(self) -> None:
        self.logged: list[tuple[dict, int | None]] = []
        self.finished = False

    def log(self, data: dict, step: int | None = None) -> None:
        self.logged.append((data, step))

    def finish(self) -> None:
        self.finished = True


def test_disabled_mode_is_noop(monkeypatch) -> None:
    called = {"init": 0}

    def _init(**kwargs):  # type: ignore[no-untyped-def]
        called["init"] += 1
        return _FakeRun()

    monkeypatch.setattr(tracker_mod, "swanlab", type("S", (), {"init": _init, "Image": tracker_mod.swanlab.Image}))

    t = tracker_mod.SwanLabTracker("p", "e", mode="disabled")
    t.log_metrics({"a": 1})
    t.finish()
    assert called["init"] == 0


def test_cloud_init_fallback_to_local(monkeypatch, caplog) -> None:
    calls: list[str] = []

    def _init(**kwargs):  # type: ignore[no-untyped-def]
        calls.append(kwargs.get("mode"))
        if kwargs.get("mode") == "cloud":
            raise RuntimeError("cloud down")
        return _FakeRun()

    fake_swanlab = type("S", (), {"init": _init, "Image": tracker_mod.swanlab.Image})
    monkeypatch.setattr(tracker_mod, "swanlab", fake_swanlab)

    with caplog.at_level(logging.WARNING):
        t = tracker_mod.SwanLabTracker("p", "e", mode="cloud")

    assert calls == ["cloud", "local"]
    assert t.mode == "local"
    assert "falling back to local" in caplog.text


def test_log_metrics_fallback_does_not_crash(monkeypatch, caplog) -> None:
    run_cloud = _FakeRun()
    run_local = _FakeRun()
    state = {"mode": "cloud"}

    def _init(**kwargs):  # type: ignore[no-untyped-def]
        state["mode"] = kwargs.get("mode")
        return run_cloud if state["mode"] == "cloud" else run_local

    def _cloud_log_raises(data: dict, step: int | None = None) -> None:
        raise RuntimeError("cloud write failed")

    run_cloud.log = _cloud_log_raises  # type: ignore[assignment]

    fake_swanlab = type("S", (), {"init": _init, "Image": tracker_mod.swanlab.Image})
    monkeypatch.setattr(tracker_mod, "swanlab", fake_swanlab)

    t = tracker_mod.SwanLabTracker("p", "e", mode="cloud")
    with caplog.at_level(logging.WARNING):
        t.log_metrics({"m": 1}, step=3)

    assert t.mode == "local"
    assert run_local.logged == [({"m": 1}, 3)]
    assert "switching to local" in caplog.text

