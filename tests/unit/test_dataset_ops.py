from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from app.utils.dataset_ops import (
    compute_dataset_stats,
    convert_coco_to_yolo,
    convert_voc_to_yolo,
    convert_yolo_to_coco,
    list_dataset_versions,
    preview_dataset_page,
    record_dataset_version,
)


def test_preview_dataset_page_yolo_paginates(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()

    for i in range(3):
        img = Image.new("RGB", (16, 16), color=(i * 20, 0, 0))
        img.save(images / f"{i}.png")
        (labels / f"{i}.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")

    out, info = preview_dataset_page(tmp_path, fmt="yolo", page=1, page_size=2)
    assert len(out) == 2
    assert info["total_images"] == 3


def test_preview_dataset_page_coco_resolves_images_from_root_images_dir(tmp_path: Path) -> None:
    images = tmp_path / "images"
    ann_dir = tmp_path / "annotations" / "COCO_CV" / "Annotations"
    images.mkdir(parents=True)
    ann_dir.mkdir(parents=True)

    img = Image.new("RGB", (16, 16), color=(255, 0, 0))
    img.save(images / "a.jpg")

    coco = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 16, "height": 16}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 8, 8]}],
        "categories": [{"id": 1, "name": "fire"}],
    }
    (ann_dir / "train.json").write_text(json.dumps(coco), encoding="utf-8")

    out, info = preview_dataset_page(tmp_path, fmt="coco", page=1, page_size=1)

    assert len(out) == 1
    assert info["total_images"] == 1


def test_compute_dataset_stats_yolo_counts_classes(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()

    img = Image.new("RGB", (16, 16), color=(0, 0, 0))
    img.save(images / "a.png")
    (labels / "a.txt").write_text("0 0.5 0.5 0.5 0.5\n1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    stats = compute_dataset_stats(tmp_path, fmt="yolo")
    assert stats["total_images"] == 1
    assert stats["class_distribution"]["0"] == 1
    assert stats["class_distribution"]["1"] == 1


def test_convert_coco_to_yolo_writes_labels_and_data_yaml(tmp_path: Path) -> None:
    coco = {
        "images": [{"id": 1, "file_name": "images/a.jpg", "width": 100, "height": 50}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 10, "bbox": [10, 5, 20, 10]}],
        "categories": [{"id": 10, "name": "cat"}],
    }
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "a.jpg").write_bytes(b"")
    coco_path = tmp_path / "_annotations.coco.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    out_dir = tmp_path / "out"
    res = convert_coco_to_yolo(tmp_path, output_dir=out_dir)
    assert Path(res["data_yaml"]).exists()
    assert (out_dir / "labels" / "a.txt").exists()
    assert (out_dir / "images" / "a.jpg").exists()
    assert (out_dir / "labels" / "a.txt").read_text(encoding="utf-8").strip().split()[0] == "0"
    assert list_dataset_versions(out_dir)
    assert not (tmp_path / ".dataset_versions.json").exists()


def test_convert_yolo_to_coco_writes_json_and_copies_images(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()

    img = Image.new("RGB", (20, 10), color=(0, 0, 0))
    img.save(images / "a.png")
    (labels / "a.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    (tmp_path / "data.yaml").write_text(
        "path: .\ntrain: images\nval: images\nnames:\n  0: cat\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_yolo_to_coco"
    res = convert_yolo_to_coco(tmp_path, output_dir=out_dir)
    coco = json.loads(Path(res["coco_json"]).read_text(encoding="utf-8"))
    assert coco["categories"][0]["name"] == "cat"
    assert coco["images"][0]["width"] == 20
    assert coco["images"][0]["height"] == 10
    assert len(coco["annotations"]) == 1
    assert (out_dir / "images" / "a.png").exists()
    assert list_dataset_versions(out_dir)
    assert not (tmp_path / ".dataset_versions.json").exists()


def test_convert_voc_to_yolo_writes_labels_and_data_yaml(tmp_path: Path) -> None:
    (tmp_path / "JPEGImages").mkdir()
    (tmp_path / "Annotations").mkdir()

    img = Image.new("RGB", (100, 50), color=(0, 0, 0))
    img.save(tmp_path / "JPEGImages" / "a.jpg")

    (tmp_path / "Annotations" / "a.xml").write_text(
        """<annotation>
  <filename>a.jpg</filename>
  <size><width>100</width><height>50</height></size>
  <object>
    <name>cat</name>
    <bndbox><xmin>10</xmin><ymin>5</ymin><xmax>30</xmax><ymax>15</ymax></bndbox>
  </object>
</annotation>
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_voc_to_yolo"
    res = convert_voc_to_yolo(tmp_path, output_dir=out_dir)
    assert Path(res["data_yaml"]).exists()
    assert (out_dir / "labels" / "a.txt").exists()
    assert (out_dir / "labels" / "a.txt").read_text(encoding="utf-8").strip().split()[0] == "0"
    assert (out_dir / "images" / "a.jpg").exists()
    assert list_dataset_versions(out_dir)
    assert not (tmp_path / ".dataset_versions.json").exists()


def test_record_and_list_dataset_versions(tmp_path: Path) -> None:
    record_dataset_version(tmp_path, action="detect", details={"format": "yolo"})
    versions = list_dataset_versions(tmp_path)
    assert versions[0]["action"] == "detect"
