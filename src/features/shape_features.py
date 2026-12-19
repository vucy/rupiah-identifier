"""Geometric features derived from an ROI foreground mask."""

from __future__ import annotations

import cv2
import numpy as np


SHAPE_FEATURE_NAMES = (
    "mask_area_ratio",
    "bounding_aspect_ratio",
    "contour_area_ratio",
    "extent",
    "solidity",
    "perimeter_normalized",
    "circularity",
    "equivalent_diameter_ratio",
)


def extract_shape_features(mask: np.ndarray) -> np.ndarray:
    """Return eight scale-normalized shape descriptors in a stable order."""
    height, width = mask.shape
    image_area = float(height * width)
    foreground_area = float(cv2.countNonZero(mask))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or foreground_area <= 0:
        return np.zeros(len(SHAPE_FEATURE_NAMES), dtype=np.float32)

    contour = max(contours, key=cv2.contourArea)
    contour_area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, box_width, box_height = cv2.boundingRect(contour)
    box_area = float(box_width * box_height)
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    aspect_ratio = float(box_width / box_height) if box_height else 0.0
    extent = contour_area / box_area if box_area else 0.0
    solidity = contour_area / hull_area if hull_area else 0.0
    circularity = (4.0 * np.pi * contour_area / (perimeter * perimeter)) if perimeter > 0 else 0.0
    perimeter_normalized = perimeter / (2.0 * (height + width))
    equivalent_diameter_ratio = (2.0 * np.sqrt(contour_area / np.pi) / np.sqrt(image_area)) if contour_area > 0 else 0.0

    values = np.array(
        [foreground_area / image_area, aspect_ratio, contour_area / image_area,
         extent, solidity, perimeter_normalized, circularity, equivalent_diameter_ratio],
        dtype=np.float32,
    )
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
