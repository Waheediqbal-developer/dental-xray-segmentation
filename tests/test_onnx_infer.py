"""Post-processing checks for the ONNX reference (no model file needed)."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from dentalseg.onnx_infer import N_CLASSES, N_MASK, letterbox, nms, postprocess  # noqa: E402

IH, IW = 64, 128          # model input
PH, PW = 16, 32           # prototype resolution


def make_outputs(cands):
    """cands: list of (cx, cy, w, h, cls, score) in input pixels."""
    out0 = np.zeros((1, 4 + N_CLASSES + N_MASK, len(cands)), np.float32)
    for i, (cx, cy, w, h, c, s) in enumerate(cands):
        out0[0, :4, i] = cx, cy, w, h
        out0[0, 4 + c, i] = s
        out0[0, 4 + N_CLASSES, i] = 10.0        # mask = sigmoid(10 * proto0)
    protos = np.zeros((1, N_MASK, PH, PW), np.float32)
    protos[0, 0] = 1.0                            # proto 0 is "on" everywhere
    return out0, protos


def test_letterbox_centres_and_pads():
    img = np.full((50, 50, 3), 255, np.uint8)
    out, r, (left, top) = letterbox(img, (IH, IW))
    assert out.shape == (IH, IW, 3)
    assert r == pytest.approx(64 / 50)
    assert top == 0 and left == (IW - 64) // 2
    assert out[0, 0, 0] == 114 and out[IH // 2, IW // 2, 0] == 255


def test_nms_suppresses_overlaps_only():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    assert nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5) == [0, 2]


def test_postprocess_is_per_class_and_crops_masks():
    out0, protos = make_outputs([
        (32, 32, 20, 20, 0, 0.9),
        (33, 32, 20, 20, 0, 0.6),     # same tooth, same class: suppressed
        (33, 32, 20, 20, 1, 0.7),     # same place, other class: kept (per-class NMS)
        (100, 32, 10, 10, 5, 0.1),    # under the confidence threshold
    ])
    dets = postprocess(out0, protos, (IH, IW), (IH, IW), 1.0, (0, 0), conf=0.25, iou=0.5)
    assert [d.cls for d in dets] == [0, 1]
    m = dets[0].mask
    assert m.shape == (IH, IW)
    assert m[32, 32] and not m[5, 100]             # mask is cropped to the box
    assert dets[0].box == pytest.approx([22, 22, 42, 42])


def test_postprocess_maps_back_through_letterbox():
    out0, protos = make_outputs([(64, 32, 32, 32, 3, 0.9)])
    # original 32x32 image scaled by 2 into the 64x128 input, padded 32 px left
    dets = postprocess(out0, protos, (32, 32), (IH, IW), 2.0, (32, 0))
    assert dets[0].box == pytest.approx([8, 8, 24, 24])
    assert dets[0].mask.shape == (32, 32)


def test_postprocess_empty():
    out0, protos = make_outputs([(32, 32, 20, 20, 0, 0.1)])
    assert postprocess(out0, protos, (IH, IW), (IH, IW), 1.0, (0, 0)) == []
