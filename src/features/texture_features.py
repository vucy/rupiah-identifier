"""Compact masked GLCM texture descriptors implemented with NumPy."""

from __future__ import annotations

import numpy as np


GLCM_LEVELS = 16
GLCM_OFFSETS = ((0, 1), (1, 0), (1, 1))
GLCM_PROPERTIES = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "asm")


def _pair_slices(height: int, width: int, dy: int, dx: int) -> tuple[tuple[slice, slice], tuple[slice, slice]]:
    y0, y1 = max(0, -dy), min(height, height - dy)
    x0, x1 = max(0, -dx), min(width, width - dx)
    return (slice(y0, y1), slice(x0, x1)), (slice(y0 + dy, y1 + dy), slice(x0 + dx, x1 + dx))


def _glcm_properties(gray: np.ndarray, mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    height, width = gray.shape
    first_slice, second_slice = _pair_slices(height, width, dy, dx)
    first = gray[first_slice]
    second = gray[second_slice]
    valid = (mask[first_slice] > 0) & (mask[second_slice] > 0)
    if not np.any(valid):
        return np.zeros(len(GLCM_PROPERTIES), dtype=np.float32)

    a = first[valid].astype(np.int32)
    b = second[valid].astype(np.int32)
    encoded = a * GLCM_LEVELS + b
    matrix = np.bincount(encoded, minlength=GLCM_LEVELS * GLCM_LEVELS).reshape(GLCM_LEVELS, GLCM_LEVELS).astype(np.float64)
    matrix += matrix.T
    total = float(matrix.sum())
    if total <= 0:
        return np.zeros(len(GLCM_PROPERTIES), dtype=np.float32)
    matrix /= total

    levels = np.arange(GLCM_LEVELS, dtype=np.float64)
    i, j = np.meshgrid(levels, levels, indexing="ij")
    difference = np.abs(i - j)
    contrast = float(np.sum(matrix * (difference ** 2)))
    dissimilarity = float(np.sum(matrix * difference))
    homogeneity = float(np.sum(matrix / (1.0 + difference ** 2)))
    asm = float(np.sum(matrix ** 2))
    energy = float(np.sqrt(asm))
    px = matrix.sum(axis=1)
    py = matrix.sum(axis=0)
    mean_x = float(np.sum(levels * px))
    mean_y = float(np.sum(levels * py))
    std_x = float(np.sqrt(np.sum(((levels - mean_x) ** 2) * px)))
    std_y = float(np.sqrt(np.sum(((levels - mean_y) ** 2) * py)))
    if std_x <= 1e-12 or std_y <= 1e-12:
        correlation = 1.0 if np.allclose(a, b) else 0.0
    else:
        correlation = float(np.sum(matrix * (i - mean_x) * (j - mean_y)) / (std_x * std_y))
    return np.asarray([contrast, dissimilarity, homogeneity, energy, correlation, asm], dtype=np.float32)


def extract_texture_features(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return six GLCM properties for each of three one-pixel directions."""
    quantized = np.floor(gray.astype(np.float32) * (GLCM_LEVELS / 256.0)).astype(np.uint8)
    quantized = np.minimum(quantized, GLCM_LEVELS - 1)
    return np.concatenate([_glcm_properties(quantized, mask, dy, dx) for dy, dx in GLCM_OFFSETS]).astype(np.float32)
