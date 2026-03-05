from __future__ import annotations

import asyncio
import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.plugins import BaseTrainerPlugin, PluginRegistry
from app.services.auth_service import create_token_pair, register_user
import app.main as main


class _DummyPlugin(BaseTrainerPlugin):
    def __init__(self) -> None:
        self.last_device: str | None = None

    def get_supported_models(self) -> list[str]:
        return ["dummy"]

    def get_supported_tasks(self) -> list[str]:
        return ["detect"]

    def get_train_params_schema(self) -> dict:
        return {}

    def train(self, **kwargs):  # type: ignore[no-untyped-def]
        return {"ok": True}

    def get_export_formats(self) -> list[str]:
        return ["onnx"]

    def export(self, **kwargs):  # type: ignore[no-untyped-def]
        return "out.onnx"

    def predict(self, **kwargs):  # type: ignore[no-untyped-def]
        self.last_device = kwargs.get("device")
        # Single-image payload shape: list with one dict.
        return [
            {
                "boxes": {"xyxy": [[0, 0, 10, 10]], "conf": [0.9], "cls": [0]},
                "masks": None,
                "keypoints": {"xy": [[[1, 1], [2, 2]]], "conf": [[0.8, 0.7]]},
            }
        ]


def _make_headers(settings: Settings) -> dict[str, str]:
    user = asyncio.run(
        register_user(settings, username="ro", email="ro@example.com", password="pw123456", role="readonly")
    )
    access, _refresh = create_token_pair(settings, user_id=user.id)
    return {"Authorization": f"Bearer {access}"}


def _make_app(tmp_path: Path) -> TestClient:
    db_path = tmp_path / "infer.db"
    settings = Settings(
        _env_file=(),
        database_url=f"sqlite+aiosqlite:///{db_path}",
        redis_url="redis://localhost:6379/0",
        bcrypt_rounds=4,
    )
    app = main.create_app(settings=settings, mount_ui=False)
    return TestClient(app)


def _encode_image(fmt: str) -> bytes:
    img = Image.new("RGB", (16, 16), color=(120, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_predict_invalid_model_returns_422(tmp_path) -> None:
    registry = PluginRegistry()
    registry.clear()

    client = _make_app(tmp_path)
    headers = _make_headers(client.app.state.settings)

    with client:
        res = client.post(
            "/api/v1/inference/predict",
            data={"model": "unknown", "device": "cpu"},
            files={"image": ("x.png", _encode_image("PNG"), "image/png")},
            headers=headers,
        )
        assert res.status_code == 422
        assert res.json()["error"]["code"] == "HTTP_422"


def test_predict_png_jpg_bmp_and_device_passthrough(tmp_path) -> None:
    registry = PluginRegistry()
    registry.clear()
    plugin = _DummyPlugin()
    registry.register(plugin)

    client = _make_app(tmp_path)
    headers = _make_headers(client.app.state.settings)

    with client:
        for fmt, mime, name in [
            ("PNG", "image/png", "x.png"),
            ("JPEG", "image/jpeg", "x.jpg"),
            ("BMP", "image/bmp", "x.bmp"),
        ]:
            res = client.post(
                "/api/v1/inference/predict",
                data={"model": "dummy", "device": "cpu"},
                files={"image": (name, _encode_image(fmt), mime)},
                headers=headers,
            )
            assert res.status_code == 200
            body = res.json()
            assert body["model"] == "dummy"
            assert body["device"] == "cpu"
            pred = body["prediction"]
            assert pred["boxes"] is not None
            assert pred["keypoints"] is not None

        assert plugin.last_device == "cpu"


def test_batch_inference_saves_json_and_outputs(tmp_path) -> None:
    registry = PluginRegistry()
    registry.clear()
    registry.register(_DummyPlugin())

    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    output_dir.mkdir()

    (input_dir / "a.png").write_bytes(_encode_image("PNG"))
    (input_dir / "b.jpg").write_bytes(_encode_image("JPEG"))
    (input_dir / "note.txt").write_text("skip", encoding="utf-8")

    client = _make_app(tmp_path)
    headers = _make_headers(client.app.state.settings)

    with client:
        res = client.post(
            "/api/v1/inference/batch",
            json={
                "model": "dummy",
                "input_dir": str(input_dir),
                "output_dir": str(output_dir),
                "device": "cpu",
                "params": {},
                "save_annotated": True,
            },
            headers=headers,
        )
        assert res.status_code == 200
        body = res.json()
        assert body["processed"] == 2
        json_path = Path(body["json_path"])
        assert json_path.exists()
        assert (output_dir / "a.png").exists()
        assert (output_dir / "b.jpg").exists()

