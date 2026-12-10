# Tooth segmentation and FDI numbering on panoramic dental X-rays

Finds every tooth in a panoramic radiograph, outlines it, and gives it its FDI number (11-48), with an evaluation that separates *finding* a tooth from *numbering* it correctly, and a cross-dataset check on images from a different X-ray machine.

**[Try the in-browser demo](https://waheediqbal-developer.github.io/dental-xray-segmentation/)**: the model runs in your browser with ONNX Runtime Web, so X-rays never leave your computer.

| Prediction (test image) | Ground truth |
|---|---|
| ![prediction](figures/prediction.jpg) | ![ground truth](figures/ground_truth.jpg) |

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

## Results

Held-out test split: 92 radiographs, 2,403 teeth. All three models were trained with identical settings (1024 px, up to 120 epochs with early stopping) on one Kaggle T4.

| Model | Params | Mask mAP@50 | Mask mAP@50-95 | Teeth found (recall) | Precision | Numbering accuracy | Dice | ms / image (T4) |
|---|---|---|---|---|---|---|---|---|
| **YOLO26s-seg** (demo) | 11.5 M | 0.940 | 0.601 | **98.2%** | 89.7% | 89.5% | 0.895 | **72** |
| YOLO26m-seg | 27.0 M | 0.933 | **0.602** | 97.8% | **92.6%** | **89.9%** | **0.898** | 101 |
| YOLO11m-seg | 22.4 M | **0.940** | 0.597 | **98.3%** | 90.1% | 89.2% | 0.897 | 99 |

**The small model is as good as the medium ones** (every metric within about 1 point) at less than half the size and 1.4x the speed, so it is the one in the demo.

### Error analysis

![numbering confusion](figures/numbering_confusion.png)

- **Finding teeth is nearly solved; numbering is the hard part.** About 98% of teeth are found, but roughly 1 in 10 found teeth gets the wrong number.
- **96-98% of numbering errors are off by one position in the same arch** (for example 27 labelled 26, the most common confusion). The model knows *what kind* of tooth it sees but sometimes loses count along the arch, typically where teeth are missing.
- **Zero left-right errors.** No tooth was numbered as its mirror on the other side, which confirms that disabling horizontal flips was the right call.
- **Hardest tooth types:** second molars (82-84% numbered correctly) and first premolars (84%); easiest: first molars (94%).
- **40-52 teeth missed and 189-270 false positives per model** across the 92 test images; the false positives are the main thing separating precision (90-93%) from recall (98%).

**Next step:** a post-processing pass that enforces the arch order (each number used once, numbers increasing along the arch) should fix many off-by-one errors without retraining.

## Repository layout

```
dentalseg/            package: data loading + YOLO export, numbering, metrics, synthetic data,
                      onnx_infer.py (numpy reference of the browser post-processing)
docs/                 in-browser demo (GitHub Pages) and the ONNX model
figures/              result figures
notebooks/
  build_notebook.py   source of the training notebook (reviewable in git)
  train_kaggle.ipynb  run this on Kaggle
tests/                unit tests (run in CI)
```

## Run it

**Train on Kaggle (free GPU):** open `notebooks/train_kaggle.ipynb` in Kaggle (*File → Import Notebook*), set the accelerator to *GPU T4 x1* and Internet to *On*, add the "Teeth Segmentation on dental X-ray images" dataset as input, and *Run All*. Outputs (weights, metrics, plots, ONNX model) are zipped in `/kaggle/working/dental_outputs.zip`.

**Run the ONNX model in Python:**
```bash
pip install -e ".[infer]"
python -c "import cv2; from dentalseg.onnx_infer import TeethONNX; print(len(TeethONNX('docs/models/yolo26s-seg-teeth-fp16w.onnx')(cv2.imread('xray.png'))))"
```
The demo model stores its weights as float16 (`dentalseg/compress.py`), which halves the download to 21 MB with identical predictions on the example images; int8 quantization was tried and rejected because it changed tooth numbers. `onnx_infer.py` reproduces Ultralytics' predictions exactly (same teeth and numbers, mask IoU 0.96 on a test image), and the browser demo is a JavaScript port of it.

**Locally:**
```bash
pip install -e ".[train,dev]"
pytest -q
```

The notebook is tested end to end on a synthetic dataset with the same Supervisely layout (`dentalseg/synthetic.py`) before every change, so a Kaggle run doesn't fail halfway.

## License

AGPL-3.0, because the models are trained with [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0). Dataset licenses as listed above. This is a research project, not a medical device.
