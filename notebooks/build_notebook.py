"""Builds train_kaggle.ipynb from the cells below (keeps the notebook reviewable in git).

    python notebooks/build_notebook.py
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Tooth instance segmentation and FDI numbering on panoramic X-rays

Trains and compares YOLO segmentation models on the Humans in the Loop teeth dataset
(598 panoramic radiographs, every tooth outlined and numbered), evaluates them with
tooth-level metrics, and exports the demo model to ONNX for the in-browser demo.

**Run on Kaggle**
1. *Settings*: Accelerator **GPU T4 x1** (or P100), Internet **On**.
2. *Add Input*: search **"Teeth Segmentation on dental X-ray images"** (Humans in the Loop) and add it.
3. *Run All*. Training all three models takes roughly 2-3 hours on a T4.
4. Download `/kaggle/working/dental_outputs.zip` from the *Output* panel.

Code and docs: https://github.com/Waheediqbal-developer/dental-xray-segmentation"""))

cells.append(code("""# ---- configuration ----
import os
SMOKE = os.getenv("DENTALSEG_SMOKE") == "1"          # tiny CPU run used to test this notebook

MODELS = ["yolo26s-seg", "yolo26m-seg", "yolo11m-seg"]  # small (demo), medium, previous generation
DEMO_MODEL = "yolo26s-seg"                            # exported to ONNX for the browser demo
EPOCHS, IMGSZ, BATCH, PATIENCE = 120, 1024, 8, 30
INPUT_DIR = "/kaggle/input"
WORK = "/kaggle/working"
EVAL_SCALE = 0.5                                      # tooth-level metrics at half resolution (memory)

if SMOKE:
    MODELS, DEMO_MODEL = ["yolo26n-seg"], "yolo26n-seg"
    EPOCHS, IMGSZ, BATCH, PATIENCE = 1, 320, 4, 1
    INPUT_DIR, WORK = os.environ["DENTALSEG_INPUT"], os.environ["DENTALSEG_WORK"]
print(dict(SMOKE=SMOKE, MODELS=MODELS, EPOCHS=EPOCHS, IMGSZ=IMGSZ))"""))

cells.append(code("""# ---- install ----
import subprocess, sys
if not SMOKE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.4", "onnx", "onnxslim",
                    "git+https://github.com/Waheediqbal-developer/dental-xray-segmentation"], check=True)
import ultralytics, dentalseg
print("ultralytics", ultralytics.__version__, "| dentalseg", dentalseg.__version__)"""))

cells.append(code("""# ---- locate and inspect the dataset ----
from pathlib import Path
from dentalseg import data, numbering

def tree(p, depth=3, prefix=""):
    p = Path(p)
    if depth < 0: return
    kids = sorted(p.iterdir()) if p.is_dir() else []
    files = [k for k in kids if k.is_file()]
    for d in [k for k in kids if k.is_dir()]:
        n = sum(1 for _ in d.iterdir())
        print(f"{prefix}{d.name}/  ({n} entries)")
        tree(d, depth - 1, prefix + "    ")
    for f in files[:3]:
        print(f"{prefix}{f.name}")
    if len(files) > 3:
        print(f"{prefix}... {len(files) - 3} more files")

tree(INPUT_DIR, depth=3)
ROOT = data.find_supervisely_root(Path(INPUT_DIR))
print("\\nSupervisely root:", ROOT)"""))

cells.append(code("""# ---- load, describe, convert to YOLO format ----
import collections, json
import numpy as np

samples = data.load_samples(ROOT)
per_image = [len(s.teeth) for s in samples]
sizes = collections.Counter((s.width, s.height) for s in samples)
splits = collections.Counter(data.split_of(s.name) for s in samples)
print(f"{len(samples)} images, {sum(per_image)} teeth, {np.mean(per_image):.1f} teeth/image "
      f"(min {min(per_image)}, max {max(per_image)})")
print("image sizes:", dict(sizes.most_common(3)))
print("split:", dict(splits))

YOLO_DIR = Path(WORK) / "yolo"
DATA_YAML = data.export_yolo(samples, YOLO_DIR, numbering.CLASS_NAMES)
OUT = Path(WORK) / "outputs"; OUT.mkdir(parents=True, exist_ok=True)
json.dump({"images": len(samples), "teeth": int(sum(per_image)), "split": dict(splits),
           "teeth_per_image_mean": round(float(np.mean(per_image)), 2)},
          open(OUT / "dataset_stats.json", "w"), indent=2)
print(DATA_YAML.read_text()[:300])"""))

cells.append(code("""# ---- look at the ground truth ----
import cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def draw(img, teeth, title):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img.copy()
    rng = np.random.default_rng(0)
    for number, poly in teeth:
        color = tuple(int(c) for c in rng.integers(60, 255, 3))
        cv2.polylines(vis, [np.round(poly).astype(np.int32)], True, color, 2)
        cx, cy = poly.mean(0)
        cv2.putText(vis, str(numbering.universal_to_fdi(number)), (int(cx) - 12, int(cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * vis.shape[1] / 2000 + 0.3, (255, 255, 0), 2)
    plt.figure(figsize=(14, 7)); plt.imshow(vis); plt.title(title); plt.axis("off")

s = samples[0]
draw(cv2.imread(str(s.image_path)), [(t.number, t.polygon) for t in s.teeth], f"Ground truth (FDI): {s.name}")
plt.savefig(OUT / "ground_truth_example.png", dpi=110, bbox_inches="tight"); plt.show()"""))

cells.append(md("""## Train
`fliplr=0` matters: a horizontal flip turns e.g. tooth 36 (lower left first molar) into the
image of tooth 46 (lower right first molar) while keeping the label 36, which teaches the
model wrong numbers. Everything else uses Ultralytics defaults."""))

cells.append(code("""# ---- train every model ----
import time
from ultralytics import YOLO

runs = {}
for name in MODELS:
    t0 = time.time()
    model = YOLO(f"{name}.pt")
    model.train(data=str(DATA_YAML), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, patience=PATIENCE,
                fliplr=0.0, seed=0, deterministic=True, cos_lr=True, close_mosaic=10,
                project=str(Path(WORK) / "runs"), name=name, exist_ok=True, plots=True,
                device=0 if not SMOKE else "cpu", workers=2 if SMOKE else 4, verbose=False)
    runs[name] = {"weights": str(Path(WORK) / "runs" / name / "weights" / "best.pt"),
                  "train_minutes": round((time.time() - t0) / 60, 1)}
    print(f"{name}: trained in {runs[name]['train_minutes']} min")"""))

cells.append(md("""## Evaluate on the held-out test split
Two views of quality:
* **COCO mask mAP** (Ultralytics): standard and comparable with papers.
* **Tooth-level metrics** (`dentalseg.metrics`): predictions are matched to teeth by mask IoU
  regardless of label, which separates *finding* a tooth from *numbering* it correctly,
  plus Dice for outline quality."""))

cells.append(code("""# ---- evaluate ----
import pandas as pd
from dentalseg.metrics import ToothEval, polygon_to_mask

test_samples = [s for s in samples if data.split_of(s.name) == "test"]
print(len(test_samples), "test images")

def tooth_eval(weights):
    model, ev, times = YOLO(weights), ToothEval(), []
    for s in test_samples:
        h, w = int(s.height * EVAL_SCALE), int(s.width * EVAL_SCALE)
        gt = [(t.number, polygon_to_mask(t.polygon * EVAL_SCALE, h, w)) for t in s.teeth]
        t0 = time.time()
        r = model.predict(str(s.image_path), imgsz=IMGSZ, conf=0.25, retina_masks=True, verbose=False)[0]
        times.append(time.time() - t0)
        pred = []
        if r.masks is not None:
            for cls, m in zip(r.boxes.cls.cpu().numpy().astype(int), r.masks.data.cpu().numpy()):
                pred.append((cls + 1, cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0))
        ev.add_image(gt, pred)
    return ev, float(np.median(times[1:] or times)) * 1000

results = {}
for name, run in runs.items():
    m = YOLO(run["weights"]).val(data=str(DATA_YAML), split="test", imgsz=IMGSZ, batch=BATCH,
                                 plots=False, verbose=False)
    ev, ms = tooth_eval(run["weights"])
    results[name] = {"mask_mAP50": round(float(m.seg.map50), 4), "mask_mAP50_95": round(float(m.seg.map), 4),
                     "box_mAP50_95": round(float(m.box.map), 4), **ev.summary(),
                     "ms_per_image": round(ms, 1), "train_minutes": run["train_minutes"],
                     "params_M": round(sum(p.numel() for p in YOLO(run["weights"]).model.parameters()) / 1e6, 1)}
    pd.DataFrame(ev.per_tooth()).to_csv(OUT / f"per_tooth_{name}.csv", index=False)
    np.save(OUT / f"confusion_{name}.npy", ev.confusion)

table = pd.DataFrame(results).T
table.to_csv(OUT / "results.csv")
json.dump(results, open(OUT / "results.json", "w"), indent=2)
table"""))

cells.append(code("""# ---- which teeth are hard? (best model) ----
best = max(results, key=lambda k: results[k]["mask_mAP50_95"])
pt = pd.read_csv(OUT / f"per_tooth_{best}.csv")
print("best model:", best)
display(pt.sort_values("mean_dice").head(8)) if "display" in dir() else print(pt.sort_values("mean_dice").head(8))

conf = np.load(OUT / f"confusion_{best}.npy")[1:, 1:]          # drop the 'none' row/column
order = [numbering.fdi_to_universal(f) - 1 for f in
         [18,17,16,15,14,13,12,11,21,22,23,24,25,26,27,28,48,47,46,45,44,43,42,41,31,32,33,34,35,36,37,38]]
conf = conf[np.ix_(order, order)]
labels = [numbering.universal_to_fdi(i + 1) for i in order]
norm = conf / np.maximum(conf.sum(1, keepdims=True), 1)
plt.figure(figsize=(11, 9)); plt.imshow(norm, cmap="Blues", vmin=0, vmax=1)
plt.xticks(range(32), labels, rotation=90, fontsize=7); plt.yticks(range(32), labels, fontsize=7)
plt.xlabel("predicted FDI"); plt.ylabel("true FDI"); plt.title(f"Tooth numbering confusion ({best}, test set)")
plt.colorbar(fraction=0.03); plt.savefig(OUT / "numbering_confusion.png", dpi=130, bbox_inches="tight"); plt.show()"""))

cells.append(code("""# ---- qualitative examples ----
model = YOLO(runs[best]["weights"])
for i, s in enumerate(test_samples[:4]):
    r = model.predict(str(s.image_path), imgsz=IMGSZ, conf=0.25, retina_masks=True, verbose=False)[0]
    vis = r.plot(labels=True, boxes=False, conf=False)[..., ::-1]
    plt.figure(figsize=(14, 7)); plt.imshow(vis); plt.axis("off"); plt.title(f"{best} prediction: {s.name}")
    plt.savefig(OUT / f"prediction_{i}.png", dpi=110, bbox_inches="tight"); plt.close()
print("saved", len(list(OUT.glob('prediction_*.png'))), "prediction images")"""))

cells.append(code("""# ---- export the demo model for the browser (ONNX Runtime Web) ----
import shutil
onnx_path = YOLO(runs[DEMO_MODEL]["weights"]).export(format="onnx", imgsz=[IMGSZ // 2, IMGSZ],
                                                     opset=17, simplify=not SMOKE, dynamic=False)
shutil.copy(onnx_path, OUT / f"{DEMO_MODEL}-teeth.onnx")
json.dump({"model": DEMO_MODEL, "input": [1, 3, IMGSZ // 2, IMGSZ],
           "class_names_fdi": numbering.CLASS_NAMES}, open(OUT / "demo_model.json", "w"), indent=2)
print("exported", OUT / f"{DEMO_MODEL}-teeth.onnx", round(Path(onnx_path).stat().st_size / 1e6, 1), "MB")"""))

cells.append(md("""## Cross-dataset check (next step)
The real test of a medical model is a different hospital's images. This cell downloads the
Brahmi et al. panoramic dataset (CC BY 4.0, different X-ray machines) and prints its layout,
so the next version of `dentalseg` can read its annotations and evaluate the model on it."""))

cells.append(code("""# ---- download and inspect the external dataset ----
if not SMOKE:
    import urllib.request, zipfile
    ext = Path(WORK) / "external"; ext.mkdir(exist_ok=True)
    url = "https://data.mendeley.com/public-api/zip/73n3kz2k4k/download/3"
    try:
        urllib.request.urlretrieve(url, ext / "brahmi.zip")
        zipfile.ZipFile(ext / "brahmi.zip").extractall(ext / "brahmi")
        tree(ext / "brahmi", depth=4)
        (OUT / "external_layout.txt").write_text("\\n".join(str(p.relative_to(ext)) for p in
                                                 sorted((ext / "brahmi").rglob("*"))[:400]))
    except Exception as e:
        print("Could not download automatically:", e)
        print("Download it from https://data.mendeley.com/datasets/73n3kz2k4k/3 and attach it as a dataset.")"""))

cells.append(code("""# ---- package everything for download ----
for name, run in runs.items():
    shutil.copy(run["weights"], OUT / f"{name}-best.pt")
    for f in ["results.csv", "results.png", "MaskPR_curve.png"]:
        p = Path(WORK) / "runs" / name / f
        if p.exists(): shutil.copy(p, OUT / f"{name}-{f}")
shutil.make_archive(str(Path(WORK) / "dental_outputs"), "zip", OUT)
print("Download:", Path(WORK) / "dental_outputs.zip",
      round((Path(WORK) / "dental_outputs.zip").stat().st_size / 1e6, 1), "MB")
print(table.to_string())"""))

for i, cell in enumerate(cells):
    cell["id"] = f"cell-{i:02d}"   # stable ids so rebuilding gives an identical file (checked in CI)

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
})
out = Path(__file__).with_name("train_kaggle.ipynb")
nbf.write(nb, out)
print("wrote", out)
