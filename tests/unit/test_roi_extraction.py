"""Unit tests for ROI extraction."""

import numpy as np
import pytest

from src.detection.object_segmenter import DetectedObject, SegmentationResult
from src.roi.roi_extractor import ROIConfig, ROIExtractionError, extract_rois


def _segmentation(mask: np.ndarray, objects: tuple[DetectedObject, ...]) -> SegmentationResult:
    height, width = mask.shape
    return SegmentationResult(
        foreground_mask=mask,
        watershed_labels=np.zeros((height, width), dtype=np.int32),
        objects=objects,
        visualization_bgr=np.zeros((height, width, 3), dtype=np.uint8),
        threshold_value=127.0,
        polarity="bright",
    )


def test_extract_roi_preserves_crop_coordinates_mask_and_normalizes_dimensions() -> None:
    image = np.zeros((100, 180, 3), dtype=np.uint8)
    image[20:80, 30:150] = (20, 100, 220)
    mask = np.zeros((100, 180), dtype=np.uint8)
    mask[20:80, 30:150] = 255
    candidate = DetectedObject(30, 20, 120, 60, 7000.0, 0.38, 2.0, 90.0, 50.0)

    rois = extract_rois(image, _segmentation(mask, (candidate,)))

    assert len(rois) == 1
    roi = rois[0]
    assert (roi.x, roi.y, roi.width, roi.height) == (30, 20, 120, 60)
    assert roi.image_bgr.shape == (60, 120, 3)
    assert roi.mask.shape == (60, 120)
    assert roi.normalized_image_bgr.shape == (128, 256, 3)
    assert roi.normalized_mask.shape == (128, 256)
    assert np.all(roi.image_bgr == (20, 100, 220))
    assert np.count_nonzero(roi.mask) == 120 * 60


def test_extract_rois_skips_candidate_below_minimum_dimension() -> None:
    image = np.full((64, 64, 3), 90, dtype=np.uint8)
    mask = np.full((64, 64), 255, dtype=np.uint8)
    small = DetectedObject(5, 5, 10, 20, 180.0, 0.04, 2.0, 10.0, 15.0)

    rois = extract_rois(image, _segmentation(mask, (small,)), ROIConfig(min_dimension=16))

    assert rois == ()


def test_extract_rois_rejects_out_of_bounds_candidate() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:30, 10:30] = 255
    invalid = DetectedObject(50, 10, 20, 20, 300.0, 0.07, 1.0, 60.0, 20.0)

    with pytest.raises(ROIExtractionError, match="di luar batas"):
        extract_rois(image, _segmentation(mask, (invalid,)))
