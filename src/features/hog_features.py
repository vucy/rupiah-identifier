"""Fixed-size Histogram of Oriented Gradients descriptor."""

from __future__ import annotations

import cv2
import numpy as np


HOG_WINDOW = (128, 64)  # width, height; preserves the normalized ROI's 2:1 ratio
HOG_BLOCK = (16, 16)
HOG_STRIDE = (8, 8)
HOG_CELL = (8, 8)
HOG_BINS = 9


def extract_hog_features(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return a deterministic 3,780-element HOG descriptor."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    masked = cv2.bitwise_and(gray, gray, mask=mask)
    resized = cv2.resize(masked, HOG_WINDOW, interpolation=cv2.INTER_AREA)
    descriptor = cv2.HOGDescriptor(HOG_WINDOW, HOG_BLOCK, HOG_STRIDE, HOG_CELL, HOG_BINS)
    values = descriptor.compute(resized)
    if values is None:
        raise ValueError("OpenCV gagal menghitung HOG descriptor.")
    return values.reshape(-1).astype(np.float32, copy=False)
