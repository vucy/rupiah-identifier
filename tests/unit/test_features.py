"""Unit tests for deterministic and validated feature extraction."""

import cv2
import numpy as np
import pytest

from src.features import FeatureExtractionError, extract_features, extract_features_batch, get_feature_metadata, get_feature_names
from src.roi.roi_extractor import ROIResult


def _make_roi() -> ROIResult:
    image = np.zeros((128, 256, 3), dtype=np.uint8)
    cv2.rectangle(image, (24, 30), (231, 98), (30, 110, 190), thickness=-1)
    cv2.line(image, (35, 42), (220, 85), (220, 220, 220), thickness=3)
    mask = np.zeros((128, 256), dtype=np.uint8)
    cv2.rectangle(mask, (24, 30), (231, 98), 255, thickness=-1)
    return ROIResult(
        index=1, x=0, y=0, width=256, height=128,
        image_bgr=image.copy(), mask=mask.copy(),
        normalized_image_bgr=image.copy(), normalized_mask=mask.copy(),
    )


def test_extract_features_returns_stable_finite_vector_and_metadata():
    roi = _make_roi()
    first = extract_features(roi)
    second = extract_features(roi)
    metadata = get_feature_metadata()

    assert first.shape == (3830,)
    assert first.dtype == np.float32
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)
    assert len(get_feature_names()) == 3830
    assert metadata["feature_count"] == 3830
    assert len(metadata["schema_sha256"]) == 64


def test_extract_features_batch_preserves_order_and_rejects_empty_batch():
    first = _make_roi()
    second = _make_roi()
    second = ROIResult(
        index=2, x=0, y=0, width=256, height=128,
        image_bgr=second.image_bgr, mask=second.mask,
        normalized_image_bgr=np.clip(second.normalized_image_bgr.astype(np.int16) + 15, 0, 255).astype(np.uint8),
        normalized_mask=second.normalized_mask,
    )
    batch = extract_features_batch([first, second])

    assert batch.shape == (2, 3830)
    assert batch.dtype == np.float32
    assert not np.array_equal(batch[0], batch[1])
    with pytest.raises(FeatureExtractionError, match="tidak kosong"):
        extract_features_batch([])


def test_extract_features_rejects_roi_without_foreground_mask():
    roi = _make_roi()
    empty_mask = np.zeros_like(roi.normalized_mask)
    invalid_roi = ROIResult(
        index=roi.index, x=roi.x, y=roi.y, width=roi.width, height=roi.height,
        image_bgr=roi.image_bgr, mask=empty_mask,
        normalized_image_bgr=roi.normalized_image_bgr, normalized_mask=empty_mask,
    )

    with pytest.raises(FeatureExtractionError, match="foreground mask"):
        extract_features(invalid_roi)
