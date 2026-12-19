from types import SimpleNamespace

import numpy as np
import pytest

from src.detection.yolo_detector import (
    YOLOBanknoteDetector,
    YOLODetectionConfig,
    YOLODetectionError,
)


class _Boxes:
    def __init__(self, xyxy, conf):
        self.xyxy = np.asarray(xyxy, dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32)


class _Model:
    def __init__(self, boxes=None):
        self.boxes = boxes or _Boxes([[10, 20, 110, 70], [120, 30, 220, 90]], [0.9, 0.8])
        self.kwargs = None

    def predict(self, **kwargs):
        self.kwargs = kwargs
        return [SimpleNamespace(boxes=self.boxes)]


def test_detector_maps_two_yolo_boxes_to_roi_contract():
    model = _Model()
    detector = YOLOBanknoteDetector("unused.pt", model=model)
    image = np.zeros((120, 240, 3), dtype=np.uint8)
    result = detector.detect(image)
    assert len(result.objects) == 2
    assert (result.objects[0].x, result.objects[0].y, result.objects[0].width, result.objects[0].height) == (10, 20, 100, 50)
    assert result.polarity == "yolo11"
    assert model.kwargs["conf"] == pytest.approx(0.25)


def test_detector_clips_boxes_and_skips_degenerate_boundary():
    model = _Model(_Boxes([[-10, -5, 40, 30], [50, 50, 50, 70]], [0.9, 0.99]))
    detector = YOLOBanknoteDetector("unused.pt", model=model)
    result = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    assert len(result.objects) == 1
    assert (result.objects[0].x, result.objects[0].y, result.objects[0].width, result.objects[0].height) == (0, 0, 40, 30)


def test_detector_rejects_invalid_image_and_malformed_model_output():
    detector = YOLOBanknoteDetector("unused.pt", model=_Model())
    with pytest.raises(YOLODetectionError, match="NumPy ndarray"):
        detector.detect("invalid")
    bad = YOLOBanknoteDetector("unused.pt", model=_Model(_Boxes([[1, 2, 3]], [0.9])))
    with pytest.raises(YOLODetectionError, match="Bentuk output"):
        bad.detect(np.zeros((64, 64, 3), dtype=np.uint8))
