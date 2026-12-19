"""Classical computer-vision detection and segmentation components."""

from .object_segmenter import (
    DetectionConfig,
    DetectedObject,
    SegmentationError,
    SegmentationResult,
    segment_banknotes,
)

__all__ = [
    "DetectionConfig",
    "DetectedObject",
    "SegmentationError",
    "SegmentationResult",
    "segment_banknotes",
]
