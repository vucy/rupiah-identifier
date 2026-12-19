"""Thread-safe boundary for executing the inference pipeline off the Tk thread."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from src.pipeline.inference_pipeline import RupiahInferencePipeline


class InferenceTaskError(ValueError):
    """Raised when an inference task receives invalid image or pipeline input."""


def execute_inference(
    image_bgr: Any,
    pipeline: RupiahInferencePipeline | None = None,
    *,
    pipeline_factory: Callable[[], RupiahInferencePipeline] = RupiahInferencePipeline,
) -> tuple[RupiahInferencePipeline, Any]:
    """Create/reuse a pipeline and execute one validated BGR image.

    This function contains no Tkinter calls and is safe to invoke from a worker
    thread. The returned pipeline is passed back to the UI thread for reuse.
    """
    if not isinstance(image_bgr, np.ndarray):
        raise InferenceTaskError("image_bgr harus berupa NumPy ndarray.")
    if image_bgr.dtype != np.uint8 or image_bgr.size == 0:
        raise InferenceTaskError("image_bgr harus berupa citra uint8 yang tidak kosong.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise InferenceTaskError("image_bgr harus memiliki tiga kanal BGR.")
    if image_bgr.shape[0] < 32 or image_bgr.shape[1] < 32:
        raise InferenceTaskError("Resolusi image_bgr minimal 32x32 piksel.")
    if pipeline is not None and not callable(getattr(pipeline, "process", None)):
        raise InferenceTaskError("pipeline harus menyediakan method process().")
    if not callable(pipeline_factory):
        raise InferenceTaskError("pipeline_factory harus callable.")

    active_pipeline = pipeline if pipeline is not None else pipeline_factory()
    if not callable(getattr(active_pipeline, "process", None)):
        raise InferenceTaskError("Pipeline hasil factory tidak menyediakan process().")
    result = active_pipeline.process(np.ascontiguousarray(image_bgr.copy()))
    return active_pipeline, result
