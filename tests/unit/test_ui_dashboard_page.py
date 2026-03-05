from __future__ import annotations

from app.core.device import DeviceInfo, DeviceManager
from app.ui.pages.dashboard import count_active_jobs, get_device_summary, render_recent_jobs_html, render_status_badge


def test_render_status_badge_colors_by_status() -> None:
    html = render_status_badge("completed")
    assert "background:#16a34a" in html
    assert "completed" in html


def test_count_active_jobs_counts_running_queued_cancelling() -> None:
    jobs = [{"status": "running"}, {"status": "completed"}, {"status": "queued"}, {"status": "cancelling"}]
    assert count_active_jobs(jobs) == 3


def test_render_recent_jobs_html_includes_ids_and_badges() -> None:
    html = render_recent_jobs_html([{"job_id": 1, "model": "m", "task": "detect", "status": "running"}])
    assert "#1" in html
    assert "m" in html
    assert "running" in html


def test_get_device_summary_uses_device_manager(monkeypatch) -> None:
    def _fake_devices(self):  # type: ignore[no-untyped-def]
        return [DeviceInfo(id="cpu", type="cpu", name="CPU", memory_total=1, memory_free=1)]

    monkeypatch.setattr(DeviceManager, "get_available_devices", _fake_devices)
    summary = get_device_summary()
    assert summary[0]["id"] == "cpu"
    assert summary[0]["type"] == "cpu"

