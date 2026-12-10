"""Tooth-level evaluation, complementary to COCO-style mask mAP.

For each image, predicted masks are matched one-to-one to ground-truth teeth
by mask IoU, ignoring the tooth number (Hungarian matching, IoU >= 0.5).
That separates two different questions:

  detection   was the tooth found?          recall / precision / F1
  numbering   was it given the right label?  accuracy over matched pairs
  delineation how good is the outline?       Dice over matched pairs

Per-tooth Dice and a numbering confusion matrix show which teeth are hard
(typically third molars and teeth next to gaps from missing teeth).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


def polygon_to_mask(polygon: np.ndarray, height: int, width: int) -> np.ndarray:
    import cv2
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 1)
    return mask.astype(bool)


def iou_matrix(a: list[np.ndarray], b: list[np.ndarray]) -> np.ndarray:
    if not a or not b:
        return np.zeros((len(a), len(b)))
    A = np.stack([m.reshape(-1) for m in a]).astype(np.float32)
    B = np.stack([m.reshape(-1) for m in b]).astype(np.float32)
    inter = A @ B.T
    union = A.sum(1, keepdims=True) + B.sum(1) - inter
    return inter / np.maximum(union, 1)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def match(ious: np.ndarray, threshold: float = 0.5) -> list[tuple[int, int]]:
    """Optimal one-to-one matching on IoU; pairs below the threshold are dropped."""
    if ious.size == 0:
        return []
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(-ious)
    return [(r, c) for r, c in zip(rows, cols) if ious[r, c] >= threshold]


@dataclass
class ToothEval:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    correct_number: int = 0
    dices: list[float] = field(default_factory=list)
    per_tooth_dice: dict = field(default_factory=lambda: defaultdict(list))
    per_tooth_found: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0]))  # [found, total]
    confusion: np.ndarray = field(default_factory=lambda: np.zeros((33, 33), dtype=int))  # [gt, pred], 0 = none

    def add_image(self, gt: list[tuple[int, np.ndarray]], pred: list[tuple[int, np.ndarray]],
                  iou_threshold: float = 0.5) -> None:
        """gt / pred: lists of (Universal tooth number, boolean mask)."""
        ious = iou_matrix([m for _, m in gt], [m for _, m in pred])
        pairs = match(ious, iou_threshold)
        matched_gt = {g for g, _ in pairs}
        matched_pred = {p for _, p in pairs}
        self.tp += len(pairs)
        self.fn += len(gt) - len(matched_gt)
        self.fp += len(pred) - len(matched_pred)
        for g, p in pairs:
            gn, pn = gt[g][0], pred[p][0]
            d = dice(gt[g][1], pred[p][1])
            self.dices.append(d)
            self.per_tooth_dice[gn].append(d)
            self.correct_number += int(gn == pn)
            self.confusion[gn, pn] += 1
        for i, (gn, _) in enumerate(gt):
            self.per_tooth_found[gn][1] += 1
            if i in matched_gt:
                self.per_tooth_found[gn][0] += 1
            else:
                self.confusion[gn, 0] += 1
        for j, (pn, _) in enumerate(pred):
            if j not in matched_pred:
                self.confusion[0, pn] += 1

    def summary(self) -> dict:
        p = self.tp / max(self.tp + self.fp, 1)
        r = self.tp / max(self.tp + self.fn, 1)
        return {
            "teeth_gt": self.tp + self.fn,
            "detection_precision": round(p, 4),
            "detection_recall": round(r, 4),
            "detection_f1": round(2 * p * r / max(p + r, 1e-9), 4),
            "numbering_accuracy": round(self.correct_number / max(self.tp, 1), 4),
            "mean_dice": round(float(np.mean(self.dices)) if self.dices else 0.0, 4),
        }

    def per_tooth(self) -> list[dict]:
        from .numbering import universal_to_fdi, fdi_name
        rows = []
        for n in range(1, 33):
            found, total = self.per_tooth_found.get(n, [0, 0])
            d = self.per_tooth_dice.get(n, [])
            right = int(self.confusion[n, n])
            rows.append({"fdi": universal_to_fdi(n), "tooth": fdi_name(universal_to_fdi(n)),
                         "count": total, "recall": round(found / total, 4) if total else None,
                         "numbering_acc": round(right / found, 4) if found else None,
                         "mean_dice": round(float(np.mean(d)), 4) if d else None})
        return rows
