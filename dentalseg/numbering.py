"""Tooth numbering systems.

The Humans in the Loop dataset labels teeth 1-32 "starting with the upper left
teeth and continuing clockwise to the lower left" as seen on the radiograph.
On a panoramic X-ray the patient's right side is on the image's left, so this
is the Universal Numbering System (1 = patient's upper-right third molar).

Clinicians outside the US mostly use FDI (ISO 3950) two-digit notation, so the
model is trained with Universal ids and results are reported in FDI.

Universal -> FDI
  1-8   -> 18..11  (upper right, third molar to central incisor)
  9-16  -> 21..28  (upper left)
  17-24 -> 38..31  (lower left)
  25-32 -> 41..48  (lower right)

Important consequence for training: a horizontal flip turns a left tooth into
the mirror-image right tooth, so the label would become wrong. Horizontal
flip augmentation must be disabled (fliplr=0).
"""
from __future__ import annotations

TOOTH_TYPES = ["central incisor", "lateral incisor", "canine", "first premolar",
               "second premolar", "first molar", "second molar", "third molar"]


def universal_to_fdi(n: int) -> int:
    if not 1 <= n <= 32:
        raise ValueError(f"Universal tooth number must be 1-32, got {n}")
    if n <= 8:
        return 10 + (9 - n)          # 1 -> 18, 8 -> 11
    if n <= 16:
        return 20 + (n - 8)          # 9 -> 21, 16 -> 28
    if n <= 24:
        return 30 + (25 - n)         # 17 -> 38, 24 -> 31
    return 40 + (n - 24)             # 25 -> 41, 32 -> 48


def fdi_to_universal(fdi: int) -> int:
    for n in range(1, 33):
        if universal_to_fdi(n) == fdi:
            return n
    raise ValueError(f"Not a permanent-tooth FDI number: {fdi}")


def fdi_name(fdi: int) -> str:
    quadrant = {1: "upper right", 2: "upper left", 3: "lower left", 4: "lower right"}[fdi // 10]
    return f"{quadrant} {TOOTH_TYPES[fdi % 10 - 1]}"


def mirror_universal(n: int) -> int:
    """The same tooth type on the other side of the mouth (what a horizontal flip produces)."""
    return {**{i: 17 - i for i in range(1, 17)}, **{i: 49 - i for i in range(17, 33)}}[n]


# YOLO class index k (0-31) <-> Universal number k + 1
CLASS_NAMES = [str(universal_to_fdi(k + 1)) for k in range(32)]  # names shown to users are FDI
