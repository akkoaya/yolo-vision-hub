from __future__ import annotations

import io
import zipfile
from pathlib import Path

from app.ui.pages.dataset import process_dataset_inputs


def test_process_dataset_local_path_detects_format(tmp_path: Path) -> None:
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    res = process_dataset_inputs(None, str(tmp_path), output_root=str(tmp_path / "out"))
    assert res["format"] == "yolo"


def test_process_dataset_no_inputs_returns_error(tmp_path: Path) -> None:
    res = process_dataset_inputs(None, "", output_root=str(tmp_path / "out"))
    assert "error" in res


def test_process_dataset_archive_extracts_and_detects(tmp_path: Path) -> None:
    archive = tmp_path / "ds.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("labels/a.txt", "0 0.5 0.5 0.1 0.1\n")
        zf.writestr("images/a.jpg", "")
    archive.write_bytes(buf.getvalue())

    out_root = tmp_path / "out"
    res = process_dataset_inputs(str(archive), None, output_root=str(out_root))
    assert res["format"] == "yolo"
    assert Path(res["dataset_path"]).exists()

