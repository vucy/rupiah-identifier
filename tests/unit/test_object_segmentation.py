"""Unit tests for Stage 5 OpenCV object detection and segmentation."""

import cv2
import numpy as np
import pytest

from src.detection.object_segmenter import (
    DetectionConfig,
    SegmentationError,
    segment_banknotes,
)


def _synthetic_note(background: int = 245) -> tuple[np.ndarray, np.ndarray]:
    gray = np.full((360, 640), background, dtype=np.uint8)
    cv2.rectangle(gray, (150, 105), (490, 255), 35, thickness=-1)
    cv2.rectangle(gray, (165, 120), (475, 240), 75, thickness=2)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return bgr, gray


def test_segment_banknote_detects_candidate_and_returns_valid_masks() -> None:
    bgr, gray = _synthetic_note()
    result = segment_banknotes(bgr, gray)

    assert result.foreground_mask.shape == gray.shape
    assert result.foreground_mask.dtype == np.uint8
    assert set(np.unique(result.foreground_mask)).issubset({0, 255})
    assert result.visualization_bgr.shape == bgr.shape
    assert len(result.objects) >= 1
    candidate = max(result.objects, key=lambda item: item.area)
    assert candidate.x <= 160
    assert candidate.x + candidate.width >= 480
    assert candidate.y <= 115
    assert candidate.y + candidate.height >= 245


def test_blank_image_returns_no_candidates() -> None:
    gray = np.full((240, 320), 127, dtype=np.uint8)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    result = segment_banknotes(bgr, gray)

    assert result.objects == ()
    assert result.foreground_mask.shape == gray.shape


def test_invalid_dimensions_and_configuration_are_rejected() -> None:
    bgr, gray = _synthetic_note()
    with pytest.raises(SegmentationError):
        segment_banknotes(bgr, gray[:-1, :])
    with pytest.raises(SegmentationError):
        DetectionConfig(morphology_kernel=4)
