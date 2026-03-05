from __future__ import annotations

import random
from typing import Any, Iterable


def _require_pil():  # type: ignore[no-untyped-def]
    try:
        from PIL import Image, ImageDraw

        return Image, ImageDraw
    except Exception as e:  # pragma: no cover - environment dependent
        raise ValueError("Pillow is required for visualization. Install optional deps (e.g. yolo26-vision-hub[gradio]).") from e


def _as_float(x: Any) -> float | None:
    try:
        return float(x)
    except Exception:
        return None


def _iter_points(points: Any) -> Iterable[tuple[float, float]]:
    if not isinstance(points, list):
        return []
    for p in points:
        if isinstance(p, list) and len(p) >= 2:
            x = _as_float(p[0])
            y = _as_float(p[1])
            if x is not None and y is not None:
                yield (x, y)


def annotate_prediction_on_image(image, prediction: dict[str, Any]):
    Image, ImageDraw = _require_pil()

    if prediction is None:
        return image.copy()

    out = image.copy().convert("RGBA")
    draw = ImageDraw.Draw(out, "RGBA")

    boxes = prediction.get("boxes") or {}
    xyxy = boxes.get("xyxy") or []
    conf = boxes.get("conf") or []
    cls = boxes.get("cls") or []

    for idx, box in enumerate(xyxy if isinstance(xyxy, list) else []):
        if not (isinstance(box, list) and len(box) >= 4):
            continue
        x1 = _as_float(box[0])
        y1 = _as_float(box[1])
        x2 = _as_float(box[2])
        y2 = _as_float(box[3])
        if None in (x1, y1, x2, y2):
            continue

        color = (255, 0, 0, 200)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        label = None
        c = cls[idx] if idx < len(cls) else None
        s = conf[idx] if idx < len(conf) else None
        if c is not None or s is not None:
            label_parts: list[str] = []
            if c is not None:
                try:
                    label_parts.append(str(int(float(c))))
                except Exception:
                    label_parts.append(str(c))
            if s is not None:
                try:
                    label_parts.append(f"{float(s):.2f}")
                except Exception:
                    label_parts.append(str(s))
            label = " ".join(label_parts)

        if label:
            draw.text((x1 + 2, max(0, y1 - 12)), label, fill=color)

    masks = prediction.get("masks") or {}
    polygons = masks.get("xy") if isinstance(masks, dict) else None
    if isinstance(polygons, list):
        for poly in polygons:
            pts = list(_iter_points(poly))
            if len(pts) < 3:
                continue
            r = random.randint(0, 255)
            g = random.randint(0, 255)
            b = random.randint(0, 255)
            fill = (r, g, b, 80)
            outline = (r, g, b, 200)
            draw.polygon(pts, fill=fill, outline=outline)

    keypoints = prediction.get("keypoints") or {}
    kp_xy = keypoints.get("xy") if isinstance(keypoints, dict) else None
    if isinstance(kp_xy, list):
        for item in kp_xy:
            # item may be [ [x,y], ... ] or deeper nesting (instances -> keypoints)
            if isinstance(item, list) and item and isinstance(item[0], list) and len(item[0]) >= 2:
                pts = list(_iter_points(item))
                for x, y in pts:
                    draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(0, 255, 0, 220))
            elif isinstance(item, list):
                # attempt one level deeper
                for sub in item:
                    pts = list(_iter_points(sub))
                    for x, y in pts:
                        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(0, 255, 0, 220))

    return out.convert("RGB") if image.mode != "RGBA" else out
