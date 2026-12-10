"""Load the Humans in the Loop teeth dataset and convert it to YOLO segmentation format.

The dataset is distributed in Supervisely format:

    <root>/meta.json                    class list
    <root>/<dataset>/img/<name>.jpg     radiographs
    <root>/<dataset>/ann/<name>.jpg.json  one object per tooth

Each object has `classTitle` "1".."32" (Universal numbering) and either a
`polygon` geometry (points.exterior) or a `bitmap` geometry (base64 zlib PNG
plus origin). Both are supported, so the converter does not depend on which
export of the dataset you downloaded. The folder layout is discovered, not
assumed.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class Tooth:
    number: int                       # Universal 1-32
    polygon: np.ndarray               # (N, 2) float pixel coordinates


@dataclass
class Sample:
    name: str
    image_path: Path
    width: int
    height: int
    teeth: list[Tooth] = field(default_factory=list)


# ---------------------------------------------------------------- discovery

KAGGLE_DATASET = "humansintheloop/teeth-segmentation-on-dental-x-ray-images"


def _search(search_dir: Path) -> Path | None:
    if not Path(search_dir).exists():
        return None
    candidates = sorted(Path(search_dir).rglob("meta.json"), key=lambda p: len(p.parts))
    for meta in candidates:
        if any(meta.parent.rglob("ann")):
            return meta.parent
    return None


def _on_kaggle() -> bool:
    return bool(os.getenv("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle/working").exists()


def find_supervisely_root(search_dir: Path, auto_download: bool | None = None) -> Path:
    """Find the folder that contains meta.json and at least one ann/ folder.

    On Kaggle, if the dataset is not attached as an input, it is downloaded with
    kagglehub (public dataset, no API key needed), so a wrong or missing input
    does not stop a long training run.
    """
    found = _search(search_dir)
    if found:
        return found
    if auto_download is None:
        auto_download = _on_kaggle()
    if auto_download:
        import kagglehub
        print(f"Dataset not attached; downloading {KAGGLE_DATASET} with kagglehub ...")
        found = _search(Path(kagglehub.dataset_download(KAGGLE_DATASET)))
        if found:
            return found
    raise FileNotFoundError(
        f"No Supervisely dataset (meta.json + ann/) found under {search_dir}. "
        "Attach the 'Teeth Segmentation on dental X-ray images' dataset (JSON version)."
    )


def iter_ann_files(root: Path):
    for ann_dir in sorted(Path(root).rglob("ann")):
        if ann_dir.is_dir():
            yield from sorted(ann_dir.glob("*.json"))


def image_for_ann(ann_path: Path) -> Path | None:
    img_dir = ann_path.parent.parent / "img"
    stem = ann_path.name[:-5]  # "<name>.jpg.json" -> "<name>.jpg"
    direct = img_dir / stem
    if direct.exists():
        return direct
    base = Path(stem).stem
    for ext in IMG_EXTS:
        p = img_dir / f"{base}{ext}"
        if p.exists():
            return p
    return None


# ---------------------------------------------------------------- geometry

def bitmap_to_polygon(data: str, origin: list[int]) -> np.ndarray | None:
    """Decode a Supervisely bitmap and return the largest outer contour in image coordinates."""
    import cv2
    from PIL import Image

    raw = zlib.decompress(base64.b64decode(data))
    mask = np.array(Image.open(io.BytesIO(raw)))
    if mask.ndim == 3:  # RGBA: use alpha (or any channel) as the mask
        mask = mask[..., 3] if mask.shape[2] == 4 else mask[..., 0]
    mask = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    return c + np.asarray(origin, dtype=np.float64)


def parse_object(obj: dict) -> Tooth | None:
    title = str(obj.get("classTitle", "")).strip()
    if not title.isdigit() or not 1 <= int(title) <= 32:
        return None
    geom = obj.get("geometryType")
    if geom == "polygon":
        pts = np.asarray(obj["points"]["exterior"], dtype=np.float64)
    elif geom == "bitmap":
        pts = bitmap_to_polygon(obj["bitmap"]["data"], obj["bitmap"]["origin"])
    else:
        return None
    if pts is None or len(pts) < 3:
        return None
    return Tooth(int(title), pts)


def load_samples(root: Path) -> list[Sample]:
    samples, missing = [], 0
    for ann_path in iter_ann_files(root):
        img = image_for_ann(ann_path)
        if img is None:
            missing += 1
            continue
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        h, w = ann["size"]["height"], ann["size"]["width"]
        teeth = [t for t in (parse_object(o) for o in ann.get("objects", [])) if t]
        samples.append(Sample(img.stem, img, w, h, teeth))
    if missing:
        print(f"warning: {missing} annotation files had no matching image")
    return samples


# ---------------------------------------------------------------- splits

def split_of(name: str, val: float = 0.15, test: float = 0.15) -> str:
    """Deterministic split from a hash of the file name (stable across machines and runs)."""
    h = int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else "val" if h < test + val else "train"


# ---------------------------------------------------------------- YOLO export

def to_yolo_lines(sample: Sample) -> list[str]:
    lines = []
    for t in sample.teeth:
        p = t.polygon.copy()
        p[:, 0] = np.clip(p[:, 0] / sample.width, 0, 1)
        p[:, 1] = np.clip(p[:, 1] / sample.height, 0, 1)
        coords = " ".join(f"{v:.6f}" for v in p.reshape(-1))
        lines.append(f"{t.number - 1} {coords}")  # class index = Universal number - 1
    return lines


def export_yolo(samples: list[Sample], out_dir: Path, class_names: list[str]) -> Path:
    """Write images (symlinked), labels and data.yaml. Returns the data.yaml path."""
    out_dir = Path(out_dir)
    counts = {"train": 0, "val": 0, "test": 0}
    for s in samples:
        split = split_of(s.name)
        counts[split] += 1
        img_dst = out_dir / "images" / split / s.image_path.name
        lbl_dst = out_dir / "labels" / split / f"{s.image_path.stem}.txt"
        img_dst.parent.mkdir(parents=True, exist_ok=True)
        lbl_dst.parent.mkdir(parents=True, exist_ok=True)
        if not img_dst.exists():
            try:
                img_dst.symlink_to(s.image_path.resolve())
            except OSError:
                import shutil
                shutil.copy2(s.image_path, img_dst)
        lbl_dst.write_text("\n".join(to_yolo_lines(s)) + "\n")
    yaml_path = out_dir / "data.yaml"
    names = "\n".join(f"  {i}: '{n}'" for i, n in enumerate(class_names))
    yaml_path.write_text(
        f"path: {out_dir.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")
    (out_dir / "split_counts.json").write_text(json.dumps(counts, indent=2))
    return yaml_path
