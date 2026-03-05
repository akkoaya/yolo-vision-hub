from __future__ import annotations

import json
import os
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Iterable
from xml.etree import ElementTree


SUPPORTED_DATASET_FORMATS = ["yolo", "coco", "voc"]


def _iter_files(root: Path, *, suffixes: set[str], max_files: int = 2000) -> Iterable[Path]:
    seen = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            p = Path(dirpath) / name
            if p.suffix.lower() not in suffixes:
                continue
            yield p
            seen += 1
            if seen >= max_files:
                return


def _is_yolo_label_file(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return False

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False

    # Heuristic: YOLO bbox lines: cls x_center y_center w h
    checked = 0
    for ln in lines[:10]:
        parts = ln.split()
        if len(parts) != 5:
            return False
        try:
            int(float(parts[0]))
            vals = [float(x) for x in parts[1:]]
        except Exception:
            return False
        if any(v < 0 for v in vals):
            return False
        checked += 1

    return checked > 0


def _is_coco_json(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    return "images" in data and "annotations" in data


def _is_voc_xml(path: Path) -> bool:
    try:
        root = ElementTree.parse(path).getroot()
    except Exception:
        return False
    return root.tag.lower() == "annotation"


def detect_dataset_format(dataset_dir: str | Path) -> str:
    root = Path(dataset_dir)
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Dataset directory not found: {dataset_dir}")

    # Prefer stronger signals first.
    for p in _iter_files(root, suffixes={".json"}):
        if _is_coco_json(p):
            return "coco"

    for p in _iter_files(root, suffixes={".xml"}):
        if _is_voc_xml(p):
            return "voc"

    for p in _iter_files(root, suffixes={".txt"}):
        if _is_yolo_label_file(p):
            return "yolo"

    raise ValueError(f"Unrecognized dataset format. Supported formats: {', '.join(SUPPORTED_DATASET_FORMATS)}")


def _is_within_directory(base: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(base.resolve())
        return True
    except Exception:
        return False


def extract_dataset_archive(archive_path: str | Path, *, output_dir: str | Path) -> str:
    src = Path(archive_path)
    if not src.exists() or not src.is_file():
        raise ValueError(f"Archive not found: {archive_path}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    suffix = src.suffix.lower()
    if suffix == ".zip":
        with zipfile.ZipFile(src) as zf:
            for m in zf.infolist():
                dest = out / m.filename
                if m.filename.startswith(("/", "\\")) or ".." in Path(m.filename).parts:
                    raise ValueError("Unsafe archive path detected")
                if not _is_within_directory(out, dest):
                    raise ValueError("Unsafe archive path detected")
            zf.extractall(out)
        return str(out)

    if suffix in {".tar", ".gz", ".tgz"} or src.name.lower().endswith(".tar.gz"):
        with tarfile.open(src) as tf:
            for m in tf.getmembers():
                if m.name.startswith(("/", "\\")) or ".." in Path(m.name).parts:
                    raise ValueError("Unsafe archive path detected")
                dest = out / m.name
                if not _is_within_directory(out, dest):
                    raise ValueError("Unsafe archive path detected")
            tf.extractall(out)  # noqa: S202 - validated above
        return str(out)

    raise ValueError("Unsupported archive type (supported: .zip, .tar, .tar.gz, .tgz)")

