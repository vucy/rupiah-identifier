import numpy as np
import pytest

from src.classification.prediction_validator import ValidatedPrediction
from src.roi.roi_extractor import ROIResult
from src.visualization import VisualizationError, render_visualization


def _roi(index=1, x=10, y=12, width=40, height=20):
    crop = np.full((height, width, 3), 120, dtype=np.uint8)
    mask = np.full((height, width), 255, dtype=np.uint8)
    normalized = np.zeros((128, 256, 3), dtype=np.uint8)
    normalized_mask = np.zeros((128, 256), dtype=np.uint8)
    return ROIResult(index, x, y, width, height, crop, mask, normalized, normalized_mask)


def test_render_visualization_draws_nominal_unknown_roi_and_summary():
    image = np.full((100, 140, 3), 220, dtype=np.uint8)
    rois = (_roi(1, 10, 12), _roi(2, 70, 40))
    predictions = (
        ValidatedPrediction(0, 1_000, 2.5, True),
        ValidatedPrediction(None, None, 0.1, False),
    )

    result = render_visualization(image, rois, predictions)

    assert result.annotated_image_bgr.shape == image.shape
    assert result.roi_montage_bgr.shape[0] > 0
    assert result.summary_panel_bgr.shape[1] == 420
    assert result.aggregation.total_count == 1
    assert result.aggregation.total_nominal == 1_000
    assert result.aggregation.unknown_count == 1
    assert not np.array_equal(result.annotated_image_bgr, image)


def test_render_visualization_handles_empty_roi_and_prediction_sequences():
    image = np.zeros((32, 32, 3), dtype=np.uint8)

    result = render_visualization(image, (), ())

    assert np.array_equal(result.annotated_image_bgr, image)
    assert result.aggregation.total_count == 0
    assert result.aggregation.total_nominal == 0
    assert result.aggregation.unknown_count == 0
    assert result.roi_montage_bgr.ndim == 3


def test_render_visualization_rejects_mismatched_roi_and_prediction_counts():
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    with pytest.raises(VisualizationError, match="Jumlah ROI"):
        render_visualization(image, (_roi(1, 5, 5),), ())
