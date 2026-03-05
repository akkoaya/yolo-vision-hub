from __future__ import annotations

import json
from pathlib import Path

from PIL import Image


def test_prediction_to_table_rows_handles_boxes() -> None:
    from app.ui.pages.inference import prediction_to_table_rows

    pred = {"boxes": {"xyxy": [[1, 2, 3, 4], [5, 6, 7, 8]], "conf": [0.9, 0.8], "cls": [0, 1]}}
    rows = prediction_to_table_rows(pred)
    assert rows[0][0] == 0
    assert rows[0][1] == 0
    assert rows[0][2] == 0.9
    assert rows[1][3] == 5


def test_stream_batch_inference_writes_json_and_yields_progress(tmp_path, monkeypatch) -> None:
    from app.ui.pages import inference as inference_page

    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    output_dir.mkdir()

    for i in range(6):
        img = Image.new("RGB", (8, 8), color=(i * 10, 0, 0))
        img.save(input_dir / f"{i}.png")

    def _fake_predict_single_image(*, model, image, device, params=None):  # type: ignore[no-untyped-def]
        return {"boxes": {"xyxy": [[0, 0, 1, 1]], "conf": [0.5], "cls": [0]}, "masks": None, "keypoints": None}

    monkeypatch.setattr(inference_page, "predict_single_image", _fake_predict_single_image)

    items = list(
        inference_page.stream_batch_inference(
            model="dummy",
            device="cpu",
            input_dir=str(input_dir),
            output_dir=str(output_dir),
        )
    )

    assert items[-1][0] == 100
    json_path = Path(items[-1][3])
    assert json_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(data) == 6
    assert (output_dir / "0.png").exists()


def test_stream_batch_inference_invalid_dir_yields_error(tmp_path) -> None:
    from app.ui.pages.inference import stream_batch_inference

    items = list(
        stream_batch_inference(
            model="dummy",
            device="cpu",
            input_dir=str(tmp_path / "missing"),
            output_dir=str(tmp_path / "out"),
        )
    )
    assert items[0][0] == 0
    assert "not found" in items[0][2].lower()
