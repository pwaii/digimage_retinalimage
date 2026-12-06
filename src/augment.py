"""Data augmentation for training: random flip + rotation.

This is NOT part of preprocessing. Preprocessing (src/preprocess.py) runs once
and its output is saved and shared by every model. Augmentation runs on the fly
while training, on the TRAIN split only, with a new random draw every epoch;
never on val/test. It is used by the models that are trained over many epochs
(ResNet-50, CNN).

Valid for fundus photos because the DR grade does not depend on the
orientation of the eye (a horizontal flip turns a left eye into a right eye).
Apply it to preprocessed images: the eye is then a centred disc, so rotation
does not cut it off.

Usage:
    from src.augment import augment
    img = augment(img)          # inside the training data loader, train split only
"""
from __future__ import annotations

import cv2
import numpy as np


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate about the centre by `angle` degrees (counter-clockwise), black fill."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def augment(
    img: np.ndarray,
    rng: np.random.Generator | None = None,
    flip: bool = True,
    max_angle: float = 180.0,
) -> np.ndarray:
    """Random horizontal/vertical flip (each with probability 0.5) and a random
    rotation in [-max_angle, max_angle] degrees. Pass `rng` for reproducibility."""
    rng = np.random.default_rng() if rng is None else rng
    if flip:
        if rng.random() < 0.5:
            img = img[:, ::-1]
        if rng.random() < 0.5:
            img = img[::-1]
    if max_angle:
        img = rotate(img, rng.uniform(-max_angle, max_angle))
    return np.ascontiguousarray(img)
