
"""Unit tests for the YOLO11 + ResNet18 inference pipeline."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from src.detection.object_segmenter import SegmentationResult
from src.pipeline.inference_pipeline import (
    InferencePipelineError,
    RupiahInferencePipeline,
)


def _make_segmentation(
    height: int = 64,
    width: int = 64,
) -> SegmentationResult:
    return SegmentationResult(
        foreground_mask=np.zeros((height, width), dtype=np.uint8),
        watershed_labels=np.zeros((height, width), dtype=np.int32),
        objects=(),
        visualization_bgr=np.zeros(
            (height, width, 3),
            dtype=np.uint8,
        ),
        threshold_value=0.0,
        polarity="yolo11",
    )


def _make_pipeline(detector, predictor):
    pipeline = object.__new__(RupiahInferencePipeline)
    pipeline.detector = detector
    pipeline.predictor = predictor
    pipeline.roi_config = object()
    return pipeline


def _make_preprocessed():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    return SimpleNamespace(
        image_bgr=image,
        gray=np.zeros((64, 64), dtype=np.uint8),
    )


def test_process_runs_yolo_roi_resnet18_and_visualization():
    segmentation = _make_segmentation()
    roi = object()
    prediction = object()
    visualization = SimpleNamespace(
        aggregation=SimpleNamespace(total_nominal=10000)
    )

    detector = Mock()
    detector.detect.return_value = segmentation

    predictor = Mock()
    predictor.predict.return_value = (prediction,)

    pipeline = _make_pipeline(detector, predictor)

    with (
        patch(
            "src.pipeline.inference_pipeline.preprocess_image",
            return_value=_make_preprocessed(),
        ),
        patch(
            "src.pipeline.inference_pipeline.extract_rois",
            return_value=(roi,),
        ) as extract_mock,
        patch(
            "src.pipeline.inference_pipeline.render_visualization",
            return_value=visualization,
        ),
    ):
        result = pipeline.process(
            np.zeros((64, 64, 3), dtype=np.uint8)
        )

    detector.detect.assert_called_once()
    extract_mock.assert_called_once()
    predictor.predict.assert_called_once_with((roi,))

    assert result.segmentation is segmentation
    assert result.rois == (roi,)
    assert result.predictions == (prediction,)
    assert result.aggregation.total_nominal == 10000


def test_process_accepts_empty_yolo_detection_without_classification():
    segmentation = _make_segmentation()
    visualization = SimpleNamespace(
        aggregation=SimpleNamespace(total_nominal=0)
    )

    detector = Mock()
    detector.detect.return_value = segmentation

    predictor = Mock()

    pipeline = _make_pipeline(detector, predictor)

    with (
        patch(
            "src.pipeline.inference_pipeline.preprocess_image",
            return_value=_make_preprocessed(),
        ),
        patch(
            "src.pipeline.inference_pipeline.extract_rois",
            return_value=(),
        ),
        patch(
            "src.pipeline.inference_pipeline.render_visualization",
            return_value=visualization,
        ),
    ):
        result = pipeline.process(
            np.zeros((64, 64, 3), dtype=np.uint8)
        )

    detector.detect.assert_called_once()
    predictor.predict.assert_not_called()

    assert result.rois == ()
    assert result.predictions == ()
    assert result.aggregation.total_nominal == 0


def test_process_rejects_invalid_input():
    pipeline = object.__new__(RupiahInferencePipeline)

    with pytest.raises(
        InferencePipelineError,
        match="INPUT_ERROR",
    ):
        pipeline.process("not-an-image")
