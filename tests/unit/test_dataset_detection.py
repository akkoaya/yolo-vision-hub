from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

from app.utils.dataset_detection import detect_dataset_format, extract_dataset_archive


def test_detect_yolo(tmp_path: Path) -> None:
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "img1.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    assert detect_dataset_format(tmp_path) == "yolo"


def test_detect_coco(tmp_path: Path) -> None:
    (tmp_path / "_annotations.coco.json").write_text(
        json.dumps({"images": [], "annotations": [], "categories": []}), encoding="utf-8"
    )
    assert detect_dataset_format(tmp_path) == "coco"


def test_detect_voc(tmp_path: Path) -> None:
    ann = tmp_path / "Annotations"
    ann.mkdir()
    (ann / "img1.xml").write_text("<annotation></annotation>", encoding="utf-8")
    assert detect_dataset_format(tmp_path) == "voc"


def test_detect_unknown_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as e:
        detect_dataset_format(tmp_path)
    assert "Supported formats" in str(e.value)


def test_extract_archive_blocks_zip_slip(tmp_path: Path) -> None:
    archive = tmp_path / "d.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../evil.txt", "x")
    archive.write_bytes(buf.getvalue())

    with pytest.raises(ValueError):
        extract_dataset_archive(archive, output_dir=tmp_path / "out")

