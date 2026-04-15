from __future__ import annotations

import ast
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from xml.etree import ElementTree


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _iter_images(root: Path, *, max_files: int = 5000) -> Iterable[Path]:
    seen = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            p = Path(dirpath) / name
            if p.suffix.lower() not in _IMAGE_EXTS:
                continue
            yield p
            seen += 1
            if seen >= max_files:
                return


def find_coco_annotation_file(dataset_dir: str | Path) -> Path | None:
    root = Path(dataset_dir)
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if not name.lower().endswith(".json"):
                continue
            p = Path(dirpath) / name
            try:
                data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue
            if isinstance(data, dict) and "images" in data and "annotations" in data:
                return p
    return None


@dataclass(frozen=True)
class CocoIndex:
    images_by_id: dict[int, dict[str, Any]]
    image_id_by_file: dict[str, int]
    anns_by_image: dict[int, list[dict[str, Any]]]
    categories_by_id: dict[int, str]
    class_index_by_category_id: dict[int, int]
    class_names: list[str]


def load_coco_index(coco_json_path: Path) -> CocoIndex:
    data = json.loads(coco_json_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Invalid COCO JSON")

    images_by_id: dict[int, dict[str, Any]] = {}
    image_id_by_file: dict[str, int] = {}
    for img in data.get("images") or []:
        if not isinstance(img, dict):
            continue
        img_id = int(img.get("id"))
        file_name = str(img.get("file_name") or "")
        images_by_id[img_id] = img
        if file_name:
            image_id_by_file[file_name] = img_id

    categories_by_id: dict[int, str] = {}
    categories = data.get("categories") or []
    for cat in categories:
        if not isinstance(cat, dict):
            continue
        cid = int(cat.get("id"))
        categories_by_id[cid] = str(cat.get("name") or str(cid))

    # Stable contiguous indices for YOLO
    sorted_cats = sorted(categories_by_id.items(), key=lambda kv: kv[0])
    class_index_by_category_id = {cid: idx for idx, (cid, _name) in enumerate(sorted_cats)}
    class_names = [name for _cid, name in sorted_cats]

    anns_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in data.get("annotations") or []:
        if not isinstance(ann, dict):
            continue
        img_id = int(ann.get("image_id"))
        anns_by_image.setdefault(img_id, []).append(ann)

    return CocoIndex(
        images_by_id=images_by_id,
        image_id_by_file=image_id_by_file,
        anns_by_image=anns_by_image,
        categories_by_id=categories_by_id,
        class_index_by_category_id=class_index_by_category_id,
        class_names=class_names,
    )


def _resolve_coco_image_path(dataset_dir: Path, *, coco_json_path: Path, file_name: str) -> Path | None:
    file_path = Path(file_name)

    candidates: list[Path] = [
        coco_json_path.parent / file_path,
        dataset_dir / file_path,
    ]
    if file_path.parts and file_path.parts[0].lower() == "images":
        stripped = Path(*file_path.parts[1:]) if len(file_path.parts) > 1 else Path(file_path.name)
        candidates.extend([coco_json_path.parent / stripped, dataset_dir / stripped])
    else:
        candidates.extend([coco_json_path.parent / "images" / file_path, dataset_dir / "images" / file_path])

    return next((p for p in candidates if p.exists() and p.is_file()), None)


def _require_pil():  # type: ignore[no-untyped-def]
    from PIL import Image, ImageDraw

    return Image, ImageDraw


def _draw_boxes(image, boxes: list[dict[str, Any]]):  # type: ignore[no-untyped-def]
    Image, ImageDraw = _require_pil()
    out = image.copy().convert("RGBA")
    draw = ImageDraw.Draw(out, "RGBA")
    for b in boxes:
        x1, y1, x2, y2 = b["xyxy"]
        label = str(b.get("label") or "")
        color = (255, 0, 0, 200)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        if label:
            draw.text((x1 + 2, max(0, y1 - 12)), label, fill=color)
    return out.convert("RGB")


def _find_yolo_label_file(dataset_dir: Path, image_path: Path) -> Path | None:
    labels_dir = dataset_dir / "labels"
    rel = None
    try:
        rel = image_path.relative_to(dataset_dir)
    except Exception:
        rel = None

    if rel is not None and rel.parts and rel.parts[0].lower() == "images":
        candidate = labels_dir.joinpath(*rel.parts[1:]).with_suffix(".txt")
        if candidate.exists():
            return candidate

    candidate = labels_dir / (image_path.stem + ".txt")
    if candidate.exists():
        return candidate

    candidate = image_path.with_suffix(".txt")
    if candidate.exists():
        return candidate
    return None


def _parse_yolo_labels(label_path: Path, *, img_w: int, img_h: int) -> list[dict[str, Any]]:
    return _parse_yolo_labels_with_names(label_path, img_w=img_w, img_h=img_h, class_names=None)


def _parse_yolo_labels_with_names(
    label_path: Path, *, img_w: int, img_h: int, class_names: list[str] | None
) -> list[dict[str, Any]]:
    boxes: list[dict[str, Any]] = []
    for ln in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) != 5:
            continue
        try:
            cls = int(float(parts[0]))
            x, y, w, h = [float(v) for v in parts[1:]]
        except Exception:
            continue
        x1 = max(0.0, (x - w / 2) * img_w)
        y1 = max(0.0, (y - h / 2) * img_h)
        x2 = min(float(img_w), (x + w / 2) * img_w)
        y2 = min(float(img_h), (y + h / 2) * img_h)
        label = str(cls)
        if class_names is not None and 0 <= cls < len(class_names):
            label = class_names[cls]
        boxes.append({"cls": cls, "xyxy": [x1, y1, x2, y2], "label": label})
    return boxes


def _load_yolo_class_names(dataset_dir: Path) -> list[str] | None:
    yaml_path = dataset_dir / "data.yaml"
    if yaml_path.exists():
        text = yaml_path.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()

        for i, ln in enumerate(lines):
            stripped = ln.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if not stripped.startswith("names:"):
                continue

            after = stripped.split(":", 1)[1].strip()
            if after.startswith("[") and after.endswith("]"):
                try:
                    names = ast.literal_eval(after)
                except Exception:
                    names = None
                if isinstance(names, list) and all(isinstance(x, str) for x in names):
                    cleaned = [x.strip() for x in names if x.strip()]
                    return cleaned or None

            mapping: dict[int, str] = {}
            list_items: list[str] = []
            for j in range(i + 1, len(lines)):
                raw = lines[j]
                s = raw.strip()
                if not s or s.startswith("#"):
                    continue
                if raw.lstrip() == raw and ":" in s:
                    break

                if s.startswith("-"):
                    item = s[1:].strip().strip("'\"")
                    if item:
                        list_items.append(item)
                    continue

                if ":" in s:
                    k, v = s.split(":", 1)
                    k = k.strip()
                    v = v.strip().strip("'\"")
                    if k.isdigit():
                        mapping[int(k)] = v or k
                        continue

            if mapping:
                max_idx = max(mapping.keys())
                return [mapping.get(idx, str(idx)) for idx in range(max_idx + 1)]
            if list_items:
                return list_items

    for txt_name in ("classes.txt", "obj.names"):
        txt_path = dataset_dir / txt_name
        if txt_path.exists():
            names = [ln.strip() for ln in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            return names or None

    return None


def preview_dataset_page(
    dataset_dir: str | Path,
    *,
    fmt: str,
    page: int = 1,
    page_size: int = 8,
) -> tuple[list[Any], dict[str, Any]]:
    Image, _ImageDraw = _require_pil()

    root = Path(dataset_dir)
    if not root.exists() or not root.is_dir():
        raise ValueError("Dataset directory not found")

    page = max(1, int(page))
    page_size = max(1, min(32, int(page_size)))
    offset = (page - 1) * page_size

    images: list[Path] = []
    coco_images: list[tuple[Path, str]] = []
    coco_index: CocoIndex | None = None
    yolo_class_names: list[str] | None = None
    if fmt == "coco":
        coco_json = find_coco_annotation_file(root)
        if coco_json is None:
            raise ValueError("COCO annotation JSON not found")
        coco_index = load_coco_index(coco_json)
        for file_name in sorted(coco_index.image_id_by_file.keys()):
            resolved = _resolve_coco_image_path(root, coco_json_path=coco_json, file_name=file_name)
            if resolved is not None:
                coco_images.append((resolved, file_name))
    else:
        images = sorted(list(_iter_images(root)))

    total = len(coco_images) if fmt == "coco" else len(images)
    selected = (coco_images[offset : offset + page_size] if fmt == "coco" else images[offset : offset + page_size])
    out_images: list[Any] = []

    for item in selected:
        if fmt == "coco":
            img_path, coco_file_name = item
        else:
            img_path = item
            coco_file_name = None
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        boxes: list[dict[str, Any]] = []

        if fmt == "yolo":
            if yolo_class_names is None:
                yolo_class_names = _load_yolo_class_names(root)
            label_path = _find_yolo_label_file(root, img_path)
            if label_path is not None:
                boxes = _parse_yolo_labels_with_names(label_path, img_w=w, img_h=h, class_names=yolo_class_names)

        elif fmt == "coco" and coco_index is not None:
            img_id = coco_index.image_id_by_file.get(str(coco_file_name or "")) or coco_index.image_id_by_file.get(img_path.name)
            if img_id is not None:
                for ann in coco_index.anns_by_image.get(int(img_id), []):
                    bbox = ann.get("bbox") or []
                    if not (isinstance(bbox, list) and len(bbox) == 4):
                        continue
                    x, y, bw, bh = [float(v) for v in bbox]
                    cid = int(ann.get("category_id") or 0)
                    cls_idx = coco_index.class_index_by_category_id.get(cid, 0)
                    label = coco_index.categories_by_id.get(cid, str(cls_idx))
                    boxes.append({"cls": cls_idx, "xyxy": [x, y, x + bw, y + bh], "label": label})

        elif fmt == "voc":
            ann_dir = root / "Annotations"
            xml_path = ann_dir / f"{img_path.stem}.xml"
            if xml_path.exists():
                try:
                    r = ElementTree.parse(xml_path).getroot()
                    for obj in r.findall("object"):
                        name = (obj.findtext("name") or "").strip() or "obj"
                        bnd = obj.find("bndbox")
                        if bnd is None:
                            continue
                        xmin = float(bnd.findtext("xmin") or 0)
                        ymin = float(bnd.findtext("ymin") or 0)
                        xmax = float(bnd.findtext("xmax") or 0)
                        ymax = float(bnd.findtext("ymax") or 0)
                        boxes.append({"cls": 0, "xyxy": [xmin, ymin, xmax, ymax], "label": name})
                except Exception:
                    pass

        out_images.append(_draw_boxes(img, boxes) if boxes else img)

    info = {"page": page, "page_size": page_size, "total_images": total, "returned": len(out_images)}
    return out_images, info


def compute_dataset_stats(dataset_dir: str | Path, *, fmt: str) -> dict[str, Any]:
    root = Path(dataset_dir)
    if not root.exists() or not root.is_dir():
        raise ValueError("Dataset directory not found")

    class_counts: dict[str, int] = {}
    ann_per_image: list[int] = []
    image_sizes: list[tuple[int, int]] = []

    if fmt == "coco":
        coco_json = find_coco_annotation_file(root)
        if coco_json is None:
            raise ValueError("COCO annotation JSON not found")
        idx = load_coco_index(coco_json)
        for file_name, img_id in idx.image_id_by_file.items():
            img = idx.images_by_id.get(int(img_id)) or {}
            w = int(img.get("width") or 0)
            h = int(img.get("height") or 0)
            if w > 0 and h > 0:
                image_sizes.append((w, h))

            anns = idx.anns_by_image.get(int(img_id), [])
            ann_per_image.append(len(anns))
            for ann in anns:
                cid = int(ann.get("category_id") or 0)
                name = idx.categories_by_id.get(cid, str(cid))
                class_counts[name] = class_counts.get(name, 0) + 1

        total_images = len(idx.image_id_by_file)

    else:
        # YOLO/VOC: scan images and count annotations per image.
        Image, _ImageDraw = _require_pil()
        yolo_class_names = _load_yolo_class_names(root) if fmt == "yolo" else None
        images = sorted(list(_iter_images(root)))
        total_images = len(images)
        for img_path in images[:5000]:
            try:
                img = Image.open(img_path)
                image_sizes.append(img.size)
            except Exception:
                pass

            if fmt == "yolo":
                label_path = _find_yolo_label_file(root, img_path)
                count = 0
                if label_path is not None and label_path.exists():
                    for ln in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                        parts = ln.strip().split()
                        if len(parts) == 5:
                            cls = parts[0]
                            try:
                                cls_idx = int(float(cls))
                            except Exception:
                                cls_idx = -1
                            name = (
                                yolo_class_names[cls_idx]
                                if yolo_class_names is not None and 0 <= cls_idx < len(yolo_class_names)
                                else cls
                            )
                            class_counts[name] = class_counts.get(name, 0) + 1
                            count += 1
                ann_per_image.append(count)

            elif fmt == "voc":
                ann_dir = root / "Annotations"
                xml_path = ann_dir / f"{img_path.stem}.xml"
                count = 0
                if xml_path.exists():
                    try:
                        r = ElementTree.parse(xml_path).getroot()
                        for obj in r.findall("object"):
                            name = (obj.findtext("name") or "").strip() or "obj"
                            class_counts[name] = class_counts.get(name, 0) + 1
                            count += 1
                    except Exception:
                        pass
                ann_per_image.append(count)

            else:
                ann_per_image.append(0)

    total_annotations = sum(class_counts.values())
    density = {
        "min": min(ann_per_image) if ann_per_image else 0,
        "max": max(ann_per_image) if ann_per_image else 0,
        "avg": (sum(ann_per_image) / len(ann_per_image)) if ann_per_image else 0.0,
    }

    return {
        "format": fmt,
        "total_images": total_images,
        "total_annotations": total_annotations,
        "class_distribution": dict(sorted(class_counts.items(), key=lambda kv: kv[0])),
        "annotation_density": density,
        "resolution_samples": image_sizes[:200],
    }


def class_distribution_plot(class_distribution: dict[str, int]):
    import matplotlib.pyplot as plt

    labels = list(class_distribution.keys())
    values = [int(class_distribution[k]) for k in labels]

    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.6), 4))
    ax.bar(labels, values)
    ax.set_ylabel("Annotations")
    ax.set_title("Class distribution")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


def record_dataset_version(dataset_dir: str | Path, *, action: str, details: dict[str, Any]) -> None:
    root = Path(dataset_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / ".dataset_versions.json"
    try:
        existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        if not isinstance(existing, list):
            existing = []
    except Exception:
        existing = []

    existing.append({"ts": _now_iso(), "action": str(action), "details": details})
    path.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def list_dataset_versions(dataset_dir: str | Path) -> list[dict[str, Any]]:
    path = Path(dataset_dir) / ".dataset_versions.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def convert_coco_to_yolo(dataset_dir: str | Path, *, output_dir: str | Path) -> dict[str, Any]:
    root = Path(dataset_dir)
    coco_json = find_coco_annotation_file(root)
    if coco_json is None:
        raise ValueError("COCO annotation JSON not found")

    idx = load_coco_index(coco_json)
    out = Path(output_dir)
    labels_dir = out / "labels"
    images_dir = out / "images"
    labels_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    copied_images = 0
    total_converted_annotations = 0

    for file_name, img_id in idx.image_id_by_file.items():
        file_path = Path(file_name)

        candidates: list[Path] = [
            coco_json.parent / file_path,
            root / file_path,
        ]
        if file_path.parts and file_path.parts[0].lower() == "images":
            stripped = Path(*file_path.parts[1:]) if len(file_path.parts) > 1 else Path(file_path.name)
            candidates.extend([coco_json.parent / stripped, root / stripped])
        else:
            candidates.extend([coco_json.parent / "images" / file_path, root / "images" / file_path])

        src_image = next((p for p in candidates if p.exists() and p.is_file()), None)

        img_meta = idx.images_by_id.get(int(img_id)) or {}
        w = float(img_meta.get("width") or 0)
        h = float(img_meta.get("height") or 0)

        if (w <= 0 or h <= 0) and src_image is not None:
            try:
                Image, _ImageDraw = _require_pil()
                with Image.open(src_image) as im:
                    w, h = im.size
            except Exception:
                w, h = 0, 0

        if w <= 0 or h <= 0:
            continue

        rel = file_path
        if rel.is_absolute():
            rel = Path(rel.name)
        parts = [p for p in rel.parts if p not in ("", ".")]
        if parts and parts[0].lower() == "images":
            parts = parts[1:]
        rel = Path(*parts) if parts else Path(rel.name)

        if src_image is not None:
            dest_image = images_dir / rel
            dest_image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_image, dest_image)
            copied_images += 1

        lines: list[str] = []
        for ann in idx.anns_by_image.get(int(img_id), []):
            bbox = ann.get("bbox") or []
            if not (isinstance(bbox, list) and len(bbox) == 4):
                continue
            x, y, bw, bh = [float(v) for v in bbox]
            cid = int(ann.get("category_id") or 0)
            cls = idx.class_index_by_category_id.get(cid, 0)
            xc = (x + bw / 2) / w
            yc = (y + bh / 2) / h
            nw = bw / w
            nh = bh / h
            lines.append(f"{cls} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
            total_converted_annotations += 1

        label_path = labels_dir / rel.with_suffix(".txt")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written += 1

    data_yaml = out / "data.yaml"
    names = {i: n for i, n in enumerate(idx.class_names)}
    data_yaml.write_text(
        "path: .\ntrain: images\nval: images\nnames:\n"
        + "\n".join([f"  {i}: {names[i]}" for i in sorted(names)])
        + "\n",
        encoding="utf-8",
    )

    record_dataset_version(
        out,
        action="convert",
        details={
            "from": str(root),
            "to": "yolo",
            "source": str(coco_json),
            "images_copied": copied_images,
            "images_labeled": written,
            "annotations_converted": total_converted_annotations,
        },
    )
    return {
        "output_dir": str(out),
        "images_dir": str(images_dir),
        "labels_dir": str(labels_dir),
        "data_yaml": str(data_yaml),
        "images_copied": copied_images,
        "label_files": written,
        "annotations_converted": total_converted_annotations,
    }


def convert_yolo_to_coco(dataset_dir: str | Path, *, output_dir: str | Path) -> dict[str, Any]:
    Image, _ImageDraw = _require_pil()

    root = Path(dataset_dir)
    if not root.exists() or not root.is_dir():
        raise ValueError("Dataset directory not found")

    out = Path(output_dir)
    images_out = out / "images"
    images_out.mkdir(parents=True, exist_ok=True)

    image_root = root / "images" if (root / "images").exists() else root
    images = sorted(list(_iter_images(image_root)))

    class_names = _load_yolo_class_names(root) or []
    max_cls_seen = -1

    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    ann_id = 1
    img_id = 1

    for img_path in images:
        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception:
            continue

        rel = img_path.relative_to(image_root)
        dest_image = images_out / rel
        dest_image.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, dest_image)

        file_name = (Path("images") / rel).as_posix()
        coco_images.append({"id": img_id, "file_name": file_name, "width": int(w), "height": int(h)})

        label_path = _find_yolo_label_file(root, img_path)
        if label_path is not None and label_path.exists():
            for ln in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = ln.strip().split()
                if len(parts) != 5:
                    continue
                try:
                    cls = int(float(parts[0]))
                    x, y, bw_n, bh_n = [float(v) for v in parts[1:]]
                except Exception:
                    continue

                max_cls_seen = max(max_cls_seen, cls)

                bw = max(0.0, min(1.0, bw_n)) * float(w)
                bh = max(0.0, min(1.0, bh_n)) * float(h)
                x_min = max(0.0, (x - bw_n / 2) * float(w))
                y_min = max(0.0, (y - bh_n / 2) * float(h))
                x_min = min(x_min, float(w))
                y_min = min(y_min, float(h))
                bw = min(bw, float(w) - x_min)
                bh = min(bh, float(h) - y_min)
                if bw <= 0 or bh <= 0:
                    continue

                coco_annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": int(cls) + 1,
                        "bbox": [x_min, y_min, bw, bh],
                        "area": float(bw * bh),
                        "iscrowd": 0,
                        "segmentation": [],
                    }
                )
                ann_id += 1

        img_id += 1

    if max_cls_seen >= 0 and len(class_names) <= max_cls_seen:
        class_names = class_names + [str(i) for i in range(len(class_names), max_cls_seen + 1)]
    if not class_names and max_cls_seen >= 0:
        class_names = [str(i) for i in range(max_cls_seen + 1)]

    categories = [{"id": i + 1, "name": name} for i, name in enumerate(class_names)]
    coco = {"images": coco_images, "annotations": coco_annotations, "categories": categories}

    coco_json = out / "annotations.json"
    coco_json.write_text(json.dumps(coco, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    record_dataset_version(
        out,
        action="convert",
        details={
            "from": str(root),
            "to": "coco",
            "coco_json": str(coco_json),
            "images_copied": len(coco_images),
            "annotations_converted": len(coco_annotations),
        },
    )
    return {
        "output_dir": str(out),
        "images_dir": str(images_out),
        "coco_json": str(coco_json),
        "images_copied": len(coco_images),
        "annotations_converted": len(coco_annotations),
    }


def convert_voc_to_yolo(dataset_dir: str | Path, *, output_dir: str | Path) -> dict[str, Any]:
    Image, _ImageDraw = _require_pil()

    root = Path(dataset_dir)
    if not root.exists() or not root.is_dir():
        raise ValueError("Dataset directory not found")

    ann_dir = root / "Annotations"
    if not ann_dir.exists() or not ann_dir.is_dir():
        raise ValueError("VOC Annotations directory not found")

    image_root = root / "JPEGImages" if (root / "JPEGImages").exists() else root

    xml_files = sorted(list(ann_dir.glob("*.xml")))
    if not xml_files:
        raise ValueError("No VOC XML annotations found")

    parsed: list[tuple[str, int, int, list[tuple[str, tuple[float, float, float, float]]]]] = []
    class_set: set[str] = set()

    for xml_path in xml_files:
        try:
            r = ElementTree.parse(xml_path).getroot()
        except Exception:
            continue

        filename = (r.findtext("filename") or "").strip()
        if not filename:
            filename = f"{xml_path.stem}.jpg"

        size_node = r.find("size")
        w = int((size_node.findtext("width") if size_node is not None else 0) or 0)
        h = int((size_node.findtext("height") if size_node is not None else 0) or 0)

        objs: list[tuple[str, tuple[float, float, float, float]]] = []
        for obj in r.findall("object"):
            name = (obj.findtext("name") or "").strip() or "obj"
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            xmin = float(bnd.findtext("xmin") or 0)
            ymin = float(bnd.findtext("ymin") or 0)
            xmax = float(bnd.findtext("xmax") or 0)
            ymax = float(bnd.findtext("ymax") or 0)
            if xmax <= xmin or ymax <= ymin:
                continue
            class_set.add(name)
            objs.append((name, (xmin, ymin, xmax, ymax)))

        parsed.append((filename, w, h, objs))

    class_names = sorted(class_set)
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    out = Path(output_dir)
    images_out = out / "images"
    labels_out = out / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    copied_images = 0
    total_annotations = 0

    for filename, w, h, objs in parsed:
        src_img = image_root / filename
        if not src_img.exists():
            src_img = root / filename
        if not src_img.exists():
            for ext in sorted(_IMAGE_EXTS):
                candidate = image_root / f"{Path(filename).stem}{ext}"
                if candidate.exists():
                    src_img = candidate
                    break

        if not src_img.exists():
            raise ValueError(f"VOC image not found for: {filename}")

        if w <= 0 or h <= 0:
            try:
                with Image.open(src_img) as im:
                    w, h = im.size
            except Exception:
                raise ValueError(f"Unable to read VOC image size for: {filename}") from None

        dest_img = images_out / Path(filename).name
        shutil.copy2(src_img, dest_img)
        copied_images += 1

        label_path = labels_out / f"{Path(filename).stem}.txt"
        lines: list[str] = []
        for name, (xmin, ymin, xmax, ymax) in objs:
            cls = class_to_idx.get(name, 0)
            xc = ((xmin + xmax) / 2) / float(w)
            yc = ((ymin + ymax) / 2) / float(h)
            bw = (xmax - xmin) / float(w)
            bh = (ymax - ymin) / float(h)
            if bw <= 0 or bh <= 0:
                continue
            lines.append(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            total_annotations += 1

        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    data_yaml = out / "data.yaml"
    names = {i: n for i, n in enumerate(class_names)}
    data_yaml.write_text(
        "path: .\ntrain: images\nval: images\nnames:\n"
        + "\n".join([f"  {i}: {names[i]}" for i in sorted(names)])
        + "\n",
        encoding="utf-8",
    )

    record_dataset_version(
        out,
        action="convert",
        details={
            "from": str(root),
            "to": "yolo",
            "source": "voc",
            "images_copied": copied_images,
            "annotations_converted": total_annotations,
        },
    )

    return {
        "output_dir": str(out),
        "images_dir": str(images_out),
        "labels_dir": str(labels_out),
        "data_yaml": str(data_yaml),
        "images_copied": copied_images,
        "annotations_converted": total_annotations,
    }
