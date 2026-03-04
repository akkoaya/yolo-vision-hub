from __future__ import annotations

import importlib

from app.plugins import PluginRegistry
import app.plugins.ultralytics_plugin as plugin_mod


def test_plugin_registered_on_import() -> None:
    registry = PluginRegistry()
    registry.clear()

    importlib.reload(plugin_mod)
    plugin = registry.get_by_model("yolo26n")
    assert isinstance(plugin, plugin_mod.UltralyticsPlugin)


def test_train_injects_swanlab_callback_before_train(monkeypatch) -> None:
    import ultralytics

    order: list[str] = []

    class _FakeYOLO:
        def __init__(self, model, task=None, verbose=False):  # type: ignore[no-untyped-def]
            order.append("init")

        def add_callback(self, event: str, func):  # type: ignore[no-untyped-def]
            order.append("add_callback")

        def train(self, **kwargs):  # type: ignore[no-untyped-def]
            order.append("train")
            return {"ok": True}

    class _FakeTracker:
        def __init__(self) -> None:
            self.finished = False

        def log_metrics(self, metrics, *, step=None):  # type: ignore[no-untyped-def]
            return None

        def finish(self) -> None:
            self.finished = True

    monkeypatch.setattr(ultralytics, "YOLO", _FakeYOLO)

    plugin = plugin_mod.UltralyticsPlugin()
    tracker = _FakeTracker()
    out = plugin.train(model="yolo26n", data="data.yaml", task="detect", device="cpu", tracker=tracker)

    assert out["ok"] is True
    assert order.index("add_callback") < order.index("train")
    assert tracker.finished is True


def test_export_and_predict(monkeypatch) -> None:
    import ultralytics

    class _Arr:
        def __init__(self, data):
            self._data = data

        def tolist(self):  # type: ignore[no-untyped-def]
            return self._data

    class _Boxes:
        xyxy = _Arr([[0, 0, 10, 10]])
        conf = _Arr([0.9])
        cls = _Arr([1])

    class _Masks:
        xy = _Arr([[[0, 0], [1, 1], [2, 0]]])
        data = None

    class _Keypoints:
        xy = _Arr([[[1, 2], [3, 4]]])
        conf = _Arr([[0.5, 0.6]])

    class _Result:
        boxes = _Boxes()
        masks = _Masks()
        keypoints = _Keypoints()

    class _FakeYOLO:
        def __init__(self, model, task=None, verbose=False):  # type: ignore[no-untyped-def]
            self._model = model
            self._export_args = None

        def export(self, **kwargs):  # type: ignore[no-untyped-def]
            self._export_args = kwargs
            return "out.onnx"

        def predict(self, source=None, stream=False, predictor=None, **kwargs):  # type: ignore[no-untyped-def]
            return [_Result()]

    monkeypatch.setattr(ultralytics, "YOLO", _FakeYOLO)

    plugin = plugin_mod.UltralyticsPlugin()

    export_path = plugin.export(model="yolo26n", format="onnx")
    assert export_path.endswith(".onnx")

    preds = plugin.predict(model="yolo26n", source="image.jpg", device="cpu")
    assert isinstance(preds, list) and len(preds) == 1
    assert preds[0]["boxes"]["xyxy"] == [[0, 0, 10, 10]]
    assert preds[0]["masks"]["xy"][0][0] == [0, 0]
    assert preds[0]["keypoints"]["xy"][0][0] == [1, 2]

