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


def test_extract_rois_uses_full_rectangular_mask_for_feature_consistency() -> None:
    image = np.full((80, 120, 3), 100, dtype=np.uint8)
    foreground = np.zeros((80, 120), dtype=np.uint8)
    foreground[20:60, 30:90] = 255
    foreground[35:45, 50:70] = 0  # Simulate an internal segmentation hole.
    candidate = DetectedObject(
        x=30, y=20, width=60, height=40, area=2000.0,
        area_ratio=2000.0 / (80 * 120), aspect_ratio=1.5,
        centroid_x=60.0, centroid_y=40.0,
    )

    result = extract_rois(image, _segmentation(foreground, (candidate,)))

    assert len(result) == 1
    assert result[0].mask.shape == (40, 60)
    assert np.all(result[0].mask == 255)
    assert np.all(result[0].normalized_mask[
        np.any(result[0].normalized_image_bgr != 0, axis=2)
    ] == 255)


def test_extract_rois_accepts_candidate_at_minimum_dimension() -> None:
    image = np.full((40, 40, 3), 80, dtype=np.uint8)
    foreground = np.zeros((40, 40), dtype=np.uint8)
    candidate = DetectedObject(
        x=5, y=5, width=16, height=16, area=256.0,
        area_ratio=256.0 / 1600, aspect_ratio=1.0,
        centroid_x=13.0, centroid_y=13.0,
    )

    result = extract_rois(
        image, _segmentation(foreground, (candidate,)),
        ROIConfig(min_dimension=16),
    )

    assert len(result) == 1
    assert result[0].mask.shape == (16, 16)
    assert np.all(result[0].mask == 255)


def test_extract_rois_rejects_out_of_bounds_candidate() -> None:
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    foreground = np.zeros((40, 40), dtype=np.uint8)
    candidate = DetectedObject(
        x=30, y=30, width=16, height=16, area=256.0,
        area_ratio=0.16, aspect_ratio=1.0,
        centroid_x=38.0, centroid_y=38.0,
    )

    with pytest.raises(ROIExtractionError, match="di luar batas"):
        extract_rois(image, _segmentation(foreground, (candidate,)))
