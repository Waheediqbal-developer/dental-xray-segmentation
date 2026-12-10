# Tooth segmentation and FDI numbering on panoramic dental X-rays

Finds every tooth in a panoramic radiograph, outlines it, and gives it its FDI number (11-48), with an evaluation that separates *finding* a tooth from *numbering* it correctly, and a cross-dataset check on images from a different X-ray machine.

> **Status:** code, tests and the training notebook are complete. Training runs on Kaggle's free GPUs; results, the model card and the in-browser demo are added after the first training run.

![CI](https://github.com/Waheediqbal-developer/dental-xray-segmentation/actions/workflows/ci.yml/badge.svg)

## Data

| | Training / validation / test | External test (planned) |
|---|---|---|
| Dataset | [Teeth Segmentation on Dental X-ray Images](https://humansintheloop.org/resources/datasets/teeth-segmentation-dataset/) (Humans in the Loop) | [Panoramic Dental X-ray Dataset](https://data.mendeley.com/datasets/73n3kz2k4k/3) (Brahmi et al.) |
| Images | 598 panoramic radiographs, 2041 x 1024 | 107 with tooth instance annotations, 2964 x 1464 |
| Labels | one polygon per tooth, 32 tooth classes | tooth instances |
| License | annotations CC0 1.0; images from the [Panoramic radiography database](https://zenodo.org/record/4457648) (López et al.), CC BY 4.0 | CC BY 4.0 |

The split is a deterministic hash of each file name (70 / 15 / 15), so it is identical on every machine and run.

## Method

- **Models compared:** YOLO26s-seg (small, used for the browser demo), YOLO26m-seg, and YOLO11m-seg (previous generation) trained with identical settings at 1024 px.
- **Tooth numbering:** the dataset uses Universal numbering (1-32, patient's upper right third molar = 1). Models train on those ids and report FDI numbers, which most clinicians outside the US use. Conversion and tests are in `dentalseg/numbering.py`.
- **No horizontal flipping.** Flipping an X-ray turns tooth 36 (lower left first molar) into the image of tooth 46 while keeping the label 36, which would teach the model wrong numbers. Horizontal flip augmentation is disabled (`fliplr=0`).

## Evaluation

Two complementary views:

1. **COCO mask mAP@50 and mAP@50-95** from Ultralytics, comparable with published work.
2. **Tooth-level metrics** (`dentalseg/metrics.py`): predictions are matched to ground-truth teeth one-to-one by mask IoU (Hungarian matching, IoU ≥ 0.5) *ignoring the label*, which gives
   - **detection** precision / recall / F1 — was the tooth found?
   - **numbering accuracy** — of the teeth found, how many got the right FDI number?
   - **Dice** — outline quality, overall and per tooth
   - a **numbering confusion matrix** showing which teeth get mixed up (for example neighbouring molars)

Results table: *added after training*.

## Repository layout

```
dentalseg/            package: data loading + YOLO export, numbering, metrics, synthetic data
notebooks/
  build_notebook.py   source of the training notebook (reviewable in git)
  train_kaggle.ipynb  run this on Kaggle
tests/                unit tests (run in CI)
```

## Run it

**Train on Kaggle (free GPU):** open `notebooks/train_kaggle.ipynb` in Kaggle (*File → Import Notebook*), set the accelerator to *GPU T4 x1* and Internet to *On*, add the "Teeth Segmentation on dental X-ray images" dataset as input, and *Run All*. Outputs (weights, metrics, plots, ONNX model) are zipped in `/kaggle/working/dental_outputs.zip`.

**Locally:**
```bash
pip install -e ".[train,dev]"
pytest -q
```

The notebook is tested end to end on a synthetic dataset with the same Supervisely layout (`dentalseg/synthetic.py`) before every change, so a Kaggle run doesn't fail halfway.

## License

AGPL-3.0, because the models are trained with [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0). Dataset licenses as listed above. This is a research project, not a medical device.
