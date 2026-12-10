import json

import numpy as np
import pytest

from dentalseg import data, metrics, numbering
from dentalseg.synthetic import make_dataset


# ---------------- numbering

def test_universal_fdi_known_points():
    assert [numbering.universal_to_fdi(n) for n in (1, 8, 9, 16, 17, 24, 25, 32)] == [18, 11, 21, 28, 38, 31, 41, 48]


def test_universal_fdi_roundtrip_and_unique():
    fdis = [numbering.universal_to_fdi(n) for n in range(1, 33)]
    assert len(set(fdis)) == 32
    assert all(numbering.fdi_to_universal(f) == n for n, f in enumerate(fdis, start=1))


def test_mirror_maps_left_to_right_same_tooth_type():
    for n in range(1, 33):
        m = numbering.mirror_universal(n)
        assert numbering.universal_to_fdi(n) % 10 == numbering.universal_to_fdi(m) % 10  # same tooth type
        assert numbering.universal_to_fdi(n) // 10 != numbering.universal_to_fdi(m) // 10  # other quadrant
    assert numbering.fdi_name(36) == "lower left first molar"


# ---------------- data

@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("teeth") / "Teeth Segmentation JSON", n_images=10)


def test_discovers_root_and_loads_polygon_and_bitmap_objects(dataset):
    root = data.find_supervisely_root(dataset.parent)
    samples = data.load_samples(root)
    assert len(samples) == 10
    s = samples[0]
    assert s.width == 640 and 28 <= len(s.teeth) <= 32
    assert {t.number for t in s.teeth} <= set(range(1, 33))
    # bitmap teeth (numbers divisible by 5) decode to sensible polygons
    t10 = next(t for t in samples[1].teeth if t.number == 10) if any(t.number == 10 for t in samples[1].teeth) else None
    if t10 is not None:
        assert len(t10.polygon) >= 8


def test_split_is_deterministic():
    names = [f"{i}" for i in range(2000)]
    splits = [data.split_of(n) for n in names]
    assert splits == [data.split_of(n) for n in names]
    share = {k: splits.count(k) / len(splits) for k in ("train", "val", "test")}
    assert 0.6 < share["train"] < 0.8 and 0.1 < share["val"] < 0.2 and 0.1 < share["test"] < 0.2


def test_export_yolo_writes_normalised_labels(dataset, tmp_path):
    samples = data.load_samples(data.find_supervisely_root(dataset.parent))
    yaml_path = data.export_yolo(samples, tmp_path / "yolo", numbering.CLASS_NAMES)
    assert "names:" in yaml_path.read_text() and "'18'" in yaml_path.read_text()
    labels = list((tmp_path / "yolo" / "labels").rglob("*.txt"))
    assert len(labels) == 10
    for line in labels[0].read_text().split("\n"):
        if line:
            cls, *xy = line.split()
            assert 0 <= int(cls) <= 31 and len(xy) % 2 == 0
            assert all(0 <= float(v) <= 1 for v in xy)
    counts = json.loads((tmp_path / "yolo" / "split_counts.json").read_text())
    assert sum(counts.values()) == 10


def test_missing_dataset_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Teeth Segmentation"):
        data.find_supervisely_root(tmp_path)


# ---------------- metrics

def square(x, y, s=10, h=60, w=100):
    m = np.zeros((h, w), bool)
    m[y:y + s, x:x + s] = True
    return m


def test_metrics_separate_detection_from_numbering():
    ev = metrics.ToothEval()
    gt = [(1, square(0, 0)), (2, square(20, 0)), (3, square(40, 0))]
    pred = [(1, square(0, 0)),           # right tooth, right number
            (5, square(21, 0)),          # right tooth, wrong number
            (9, square(70, 40))]         # false positive; tooth 3 missed
    ev.add_image(gt, pred)
    s = ev.summary()
    assert s["detection_recall"] == pytest.approx(2 / 3, abs=1e-3)
    assert s["detection_precision"] == pytest.approx(2 / 3, abs=1e-3)
    assert s["numbering_accuracy"] == 0.5
    assert ev.confusion[2, 5] == 1 and ev.confusion[3, 0] == 1 and ev.confusion[0, 9] == 1
    rows = {r["fdi"]: r for r in ev.per_tooth()}
    assert rows[18]["recall"] == 1.0 and rows[16]["recall"] == 0.0


def test_dice_and_polygon_mask():
    m = metrics.polygon_to_mask(np.array([[0, 0], [9, 0], [9, 9], [0, 9]]), 20, 20)
    assert m.sum() == 100 and metrics.dice(m, m) == 1.0


def test_yolo_class_index_is_universal_number_minus_one_and_names_are_fdi():
    """The notebook maps predictions back with cls + 1; this pins the mapping in both directions."""
    poly = np.array([[10, 10], [20, 10], [20, 20], [10, 20]], float)
    s = data.Sample("x", None, 100, 100, [data.Tooth(1, poly), data.Tooth(19, poly), data.Tooth(32, poly)])
    assert [int(l.split()[0]) for l in data.to_yolo_lines(s)] == [0, 18, 31]
    # class index k is displayed as the FDI number of Universal k+1
    assert numbering.CLASS_NAMES[0] == "18" and numbering.CLASS_NAMES[18] == "36" and numbering.CLASS_NAMES[31] == "48"


def test_auto_download_used_when_dataset_missing(tmp_path, monkeypatch):
    import sys, types
    fake_root = make_dataset(tmp_path / "cache" / "Teeth Segmentation JSON", n_images=2)
    calls = []
    fake = types.SimpleNamespace(dataset_download=lambda slug: calls.append(slug) or str(fake_root.parent))
    monkeypatch.setitem(sys.modules, "kagglehub", fake)
    root = data.find_supervisely_root(tmp_path / "empty_input", auto_download=True)
    assert root == fake_root and calls == [data.KAGGLE_DATASET]
