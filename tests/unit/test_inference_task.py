"""Unit tests for the worker-thread inference boundary."""
import numpy as np
import pytest

from src.gui.inference_task import InferenceTaskError, execute_inference


class FakePipeline:
    def __init__(self, result="completed"):
        self.result = result
        self.received = None

    def process(self, image_bgr):
        self.received = image_bgr
        return self.result


def test_execute_inference_creates_pipeline_and_returns_result():
    image = np.zeros((64, 80, 3), dtype=np.uint8)
    pipeline = FakePipeline()
    active, result = execute_inference(
        image, pipeline_factory=lambda: pipeline
    )

    assert active is pipeline
    assert result == "completed"
    assert active.received.shape == image.shape
    assert not np.shares_memory(active.received, image)


def test_execute_inference_accepts_minimum_image_boundary_and_reuses_pipeline():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    pipeline = FakePipeline(result=42)

    active, result = execute_inference(image, pipeline)

    assert active is pipeline
    assert result == 42


def test_execute_inference_rejects_invalid_image_and_pipeline_failure():
    with pytest.raises(InferenceTaskError, match="NumPy ndarray"):
        execute_inference("invalid")

    class FailingPipeline:
        def process(self, image_bgr):
            raise RuntimeError("model unavailable")

    with pytest.raises(RuntimeError, match="model unavailable"):
        execute_inference(np.zeros((32, 32, 3), dtype=np.uint8), FailingPipeline())
