"""Generate a small fake dataset in the same Supervisely layout as the real one.

Used by the tests and to smoke-test the training notebook without the real
data or a GPU. Each image has up to 32 bright ellipse "teeth" laid out like a
dental arch; some objects are stored as polygons and some as bitmaps, the two
geometry types the real dataset can use.
"""
from __future__ import annotations

import base64
import io
import json
import zlib
from pathlib import Path

import numpy as np


def tooth_center(n: int, w: int, h: int) -> tuple[float, float]:
    """Universal n laid out left-to-right on the upper row (1-16), right-to-left on the lower row (17-32)."""
    if n <= 16:
        return w * (0.08 + 0.84 * (n - 1) / 15), h * 0.38
    return w * (0.08 + 0.84 * (32 - n) / 15), h * 0.66


def ellipse_polygon(cx, cy, rx, ry, k=24) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, k, endpoint=False)
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], axis=1)


def _bitmap(poly: np.ndarray) -> dict:
    import cv2
    from PIL import Image
    x0, y0 = np.floor(poly.min(0)).astype(int)
    x1, y1 = np.ceil(poly.max(0)).astype(int)
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.fillPoly(mask, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
    buf = io.BytesIO()
    Image.fromarray(mask * 255).save(buf, format="PNG")
    return {"data": base64.b64encode(zlib.compress(buf.getvalue())).decode(), "origin": [int(x0), int(y0)]}


def make_dataset(root: Path, n_images: int = 12, w: int = 640, h: int = 320, seed: int = 0) -> Path:
    import cv2
    rng = np.random.default_rng(seed)
    root = Path(root)
    img_dir, ann_dir = root / "ds" / "img", root / "ds" / "ann"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    (root / "meta.json").write_text(json.dumps(
        {"classes": [{"title": str(i), "shape": "polygon"} for i in range(1, 33)]}))
    for i in range(n_images):
        img = (rng.normal(40, 8, (h, w))).clip(0, 255).astype(np.uint8)
        objects = []
        missing = set(rng.choice(np.arange(1, 33), size=rng.integers(0, 4), replace=False).tolist())
        for n in range(1, 33):
            if n in missing:
                continue
            cx, cy = tooth_center(n, w, h)
            poly = ellipse_polygon(cx + rng.normal(0, 2), cy + rng.normal(0, 2), w * 0.022, h * 0.13)
            cv2.fillPoly(img, [np.round(poly).astype(np.int32)], int(150 + 3 * (n % 16)))
            if n % 5 == 0:
                objects.append({"classTitle": str(n), "geometryType": "bitmap", "bitmap": _bitmap(poly)})
            else:
                objects.append({"classTitle": str(n), "geometryType": "polygon",
                                "points": {"exterior": poly.round(1).tolist(), "interior": []}})
        name = f"{i + 1}.jpg"
        cv2.imwrite(str(img_dir / name), img)
        (ann_dir / f"{name}.json").write_text(json.dumps({"size": {"height": h, "width": w}, "objects": objects}))
    return root
