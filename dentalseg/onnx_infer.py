"""Dependency-light inference for the exported ONNX model (numpy + onnxruntime).

This is the reference implementation for the browser demo (docs/demo.js does
the same steps in JavaScript). It is tested against Ultralytics' own
predictions on the same ONNX file.

ONNX outputs (non end-to-end export):
    output0  [1, 4 + 32 + 32, N]   box (cx, cy, w, h) | 32 tooth-class scores | 32 mask coefficients
    output1  [1, 32, H/4, W/4]     mask prototypes
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_CLASSES = 32
N_MASK = 32


@dataclass
class Detection:
    cls: int              # 0-31 class index (Universal number - 1)
    score: float
    box: np.ndarray       # x1, y1, x2, y2 in original image pixels
    mask: np.ndarray      # bool, original image size


def letterbox(img: np.ndarray, new_hw: tuple[int, int], pad_value: int = 114):
    """Resize keeping aspect ratio and pad to new_hw (centered), like Ultralytics."""
    import cv2
    h, w = img.shape[:2]
    nh, nw = new_hw
    r = min(nh / h, nw / w)
    rh, rw = round(h * r), round(w * r)
    resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
    top, left = (nh - rh) // 2, (nw - rw) // 2
    out = np.full((nh, nw, 3), pad_value, dtype=np.uint8)
    out[top:top + rh, left:left + rw] = resized
    return out, r, (left, top)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    order, keep = scores.argsort()[::-1], []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][ovr <= iou]
    return keep


def postprocess(out0: np.ndarray, protos: np.ndarray, orig_hw: tuple[int, int], input_hw: tuple[int, int],
                ratio: float, pad: tuple[int, int], conf: float = 0.25, iou: float = 0.5,
                agnostic: bool = False, max_det: int = 300) -> list[Detection]:
    import cv2
    p = out0[0].T                                     # [N, 68]
    cls_scores = p[:, 4:4 + N_CLASSES]
    cls = cls_scores.argmax(1)
    score = cls_scores[np.arange(len(p)), cls]
    keep = score > conf
    p, cls, score = p[keep], cls[keep], score[keep]
    if not len(p):
        return []
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)

    # per-class NMS by offsetting boxes per class (the trick Ultralytics uses)
    offset = 0 if agnostic else cls[:, None] * 7680.0
    idx = nms(boxes + offset, score, iou)[:max_det]
    boxes, cls, score, coeffs = boxes[idx], cls[idx], score[idx], p[idx, 4 + N_CLASSES:]

    c, ph, pw = protos[0].shape
    masks = 1 / (1 + np.exp(-(coeffs @ protos[0].reshape(c, -1)))).reshape(-1, ph, pw)
    ih, iw = input_hw
    sx, sy = pw / iw, ph / ih
    oh, ow = orig_hw
    left, top = pad
    dets = []
    for b, k, s, m in zip(boxes, cls, score, masks):
        # crop the prototype mask to the box, then upsample to the input size
        x1, y1, x2, y2 = b
        crop = np.zeros_like(m)
        ys, xs = slice(max(int(y1 * sy), 0), int(np.ceil(y2 * sy))), slice(max(int(x1 * sx), 0), int(np.ceil(x2 * sx)))
        crop[ys, xs] = m[ys, xs]
        up = cv2.resize(crop, (iw, ih), interpolation=cv2.INTER_LINEAR)
        # remove letterbox padding and scale to the original image
        rh, rw = round(oh * ratio), round(ow * ratio)
        up = up[top:top + rh, left:left + rw]
        full = cv2.resize(up, (ow, oh), interpolation=cv2.INTER_LINEAR) > 0.5
        box = np.array([(x1 - left) / ratio, (y1 - top) / ratio, (x2 - left) / ratio, (y2 - top) / ratio])
        box[[0, 2]] = box[[0, 2]].clip(0, ow)
        box[[1, 3]] = box[[1, 3]].clip(0, oh)
        dets.append(Detection(int(k), float(s), box, full))
    return dets


class TeethONNX:
    def __init__(self, path: str):
        import onnxruntime as ort
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        shape = self.session.get_inputs()[0].shape
        self.input_hw = (int(shape[2]), int(shape[3]))

    def __call__(self, img_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.5, agnostic: bool = False):
        lb, r, pad = letterbox(img_bgr, self.input_hw)
        x = lb[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0   # BGR->RGB, CHW, 0-1
        out0, protos = self.session.run(None, {self.session.get_inputs()[0].name: x})
        return postprocess(out0, protos, img_bgr.shape[:2], self.input_hw, r, pad, conf, iou, agnostic)
