"""Stable feature-vector assembly for training and inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

import cv2
import numpy as np

from src.roi.roi_extractor import ROIResult
from .color_features import extract_color_features
from .hog_features import extract_hog_features
from .shape_features import SHAPE_FEATURE_NAMES, extract_shape_features
from .texture_features import GLCM_OFFSETS, GLCM_PROPERTIES, extract_texture_features


class FeatureExtractionError(ValueError):
    """Raised when an ROI cannot be converted to a valid feature vector."""


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    """Versioned extraction settings that must accompany a trained classifier."""

    schema_version: int = 1
    normalized_width: int = 256
    normalized_height: int = 128
    hsv_bins: tuple[int, int, int] = (8, 8, 8)
    glcm_levels: int = 16
    glcm_offsets: tuple[tuple[int, int], ...] = GLCM_OFFSETS
    hog_window: tuple[int, int] = (128, 64)
    hog_bins: int = 9

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


DEFAULT_FEATURE_CONFIG = FeatureConfig()


def get_feature_names() -> tuple[str, ...]:
    """Return the canonical feature names in exact vector order."""
    names = [f"hsv_{channel}_{index}" for channel in ("h", "s", "v") for index in range(8)]
    names.extend(SHAPE_FEATURE_NAMES)
    names.extend(f"glcm_{dy}_{dx}_{property_name}" for dy, dx in GLCM_OFFSETS for property_name in GLCM_PROPERTIES)
    names.extend(f"hog_{index:04d}" for index in range(3780))
    return tuple(names)


def get_feature_metadata(config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> dict[str, object]:
    """Return serializable metadata and a fingerprint for model-side auditing."""
    if not isinstance(config, FeatureConfig):
        raise FeatureExtractionError("config harus berupa FeatureConfig.")
    payload = {"config": config.to_dict(), "feature_names": get_feature_names()}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return {
        "config": config.to_dict(),
        "feature_count": len(get_feature_names()),
        "feature_names": list(get_feature_names()),
        "schema_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def _validate_roi(roi: ROIResult, config: FeatureConfig) -> None:
    if not isinstance(roi, ROIResult):
        raise FeatureExtractionError("roi harus berupa ROIResult.")
    image = roi.normalized_image_bgr
    mask = roi.normalized_mask
    expected_shape = (config.normalized_height, config.normalized_width)
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape != (*expected_shape, 3):
        raise FeatureExtractionError("normalized_image_bgr memiliki tipe atau dimensi tidak valid.")
    if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.shape != expected_shape:
        raise FeatureExtractionError("normalized_mask memiliki tipe atau dimensi tidak valid.")
    if not np.any(mask):
        raise FeatureExtractionError("ROI tidak memiliki foreground mask.")


def extract_features(roi: ROIResult, config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> np.ndarray:
    """Convert one ROI to the canonical 3,830-element float32 vector."""
    if not isinstance(config, FeatureConfig):
        raise FeatureExtractionError("config harus berupa FeatureConfig.")
    if config != DEFAULT_FEATURE_CONFIG:
        raise FeatureExtractionError("Konfigurasi ini belum didukung oleh implementasi ekstraktor.")
    _validate_roi(roi, config)
    image = roi.normalized_image_bgr
    mask = roi.normalized_mask
    try:
        hsv = extract_color_features(image, mask)
        shape = extract_shape_features(mask)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        texture = extract_texture_features(gray, mask)
        hog = extract_hog_features(image, mask)
        vector = np.concatenate((hsv, shape, texture, hog)).astype(np.float32, copy=False)
    except (cv2.error, TypeError, ValueError, FloatingPointError) as exc:
        raise FeatureExtractionError(f"Ekstraksi fitur gagal: {exc}") from exc

    expected_count = len(get_feature_names())
    if vector.shape != (expected_count,) or not np.all(np.isfinite(vector)):
        raise FeatureExtractionError("Vektor fitur memiliki dimensi atau nilai numerik tidak valid.")
    return np.ascontiguousarray(vector)


def extract_features_batch(rois: tuple[ROIResult, ...] | list[ROIResult]) -> np.ndarray:
    """Extract features in input order; reject empty or partially invalid batches."""
    if not isinstance(rois, (tuple, list)) or not rois:
        raise FeatureExtractionError("rois harus berupa list/tuple yang tidak kosong.")
    vectors = [extract_features(roi) for roi in rois]
    return np.vstack(vectors).astype(np.float32, copy=False)
