"""Region-of-interest extraction components."""

from .roi_extractor import ROIConfig, ROIExtractionError, ROIResult, extract_rois

__all__ = ["ROIConfig", "ROIExtractionError", "ROIResult", "extract_rois"]
