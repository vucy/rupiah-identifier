"""HSV histogram features for masked banknote regions."""

from __future__ import annotations

import cv2
import numpy as np


HSV_BINS = (8, 8, 8)
HSV_RANGES = ((0, 180), (0, 256), (0, 256))


def extract_color_features(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return concatenated L1-normalized H, S and V histograms (24 values)."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    features: list[np.ndarray] = []
    for channel, bins, value_range in zip(cv2.split(hsv), HSV_BINS, HSV_RANGES):
        histogram = cv2.calcHist([channel], [0], mask, [bins], list(value_range))
        values = histogram.reshape(-1).astype(np.float32)
        total = float(values.sum())
        if total > 0:
            values /= total
        features.append(values)
    return np.concatenate(features).astype(np.float32, copy=False)
