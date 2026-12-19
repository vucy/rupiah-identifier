"""Extract validated banknote regions from OpenCV segmentation results.

The segmentation mask is used to generate candidate bounding boxes upstream.
For feature extraction, each accepted bounding box uses a full rectangular mask.
This matches the training feature builder, which also uses a full mask per
ground-truth bounding box, and prevents train/inference mask-distribution mismatch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np

from src.detection.object_segmenter import SegmentationResult


class ROIExtractionError(ValueError):
    """Raised when ROI extraction input or configuration is invalid."""


@dataclass(frozen=True, slots=True)
class ROIConfig:
    """Configuration for crop validation and normalized ROI dimensions."""

    target_width: int = 256
    target_height: int = 128
    min_dimension: int = 16
    padding_value: int = 0

    def __post_init__(self) -> None:
        for name, value in (
            ("target_width", self.target_width),
            ("target_height", self.target_height),
            ("min_dimension", self.min_dimension),
            ("padding_value", self.padding_value),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ROIExtractionError(f"{name} harus berupa integer.")
        if self.target_width < 2 or self.target_height < 2:
            raise ROIExtractionError("Dimensi target minimal 2x2 piksel.")
        if self.min_dimension < 1:
            raise ROIExtractionError("min_dimension harus positif.")
        if not 0 <= self.padding_value <= 255:
            raise ROIExtractionError("padding_value harus berada pada rentang 0-255.")


@dataclass(frozen=True, slots=True)
class ROIResult:
    """A candidate crop and its normalized representation.

    Coordinates refer to the preprocessed source image and use the convention
    (x, y, width, height). Image arrays are uint8 BGR; masks are uint8 0/255.
    The feature mask is rectangular and fully foreground within the bounding box.
    """

    index: int
    x: int
    y: int
    width: int
    height: int
    image_bgr: np.ndarray
    mask: np.ndarray
    normalized_image_bgr: np.ndarray
    normalized_mask: np.ndarray


_DEFAULT_CONFIG: Final[ROIConfig] = ROIConfig()


def _validate_source(image_bgr: np.ndarray, segmentation: SegmentationResult) -> None:
    if not isinstance(image_bgr, np.ndarray):
        raise ROIExtractionError("image_bgr harus berupa NumPy ndarray.")
    if image_bgr.size == 0 or image_bgr.dtype != np.uint8:
        raise ROIExtractionError("image_bgr harus berupa citra uint8 yang tidak kosong.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ROIExtractionError("image_bgr harus memiliki 3 kanal BGR.")
    if not isinstance(segmentation, SegmentationResult):
        raise ROIExtractionError("segmentation harus berupa SegmentationResult.")
    mask = segmentation.foreground_mask
    if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.ndim != 2:
        raise ROIExtractionError("foreground_mask harus berupa ndarray grayscale uint8.")
    if mask.shape != image_bgr.shape[:2]:
        raise ROIExtractionError("Dimensi foreground_mask harus sama dengan image_bgr.")
    if not isinstance(segmentation.objects, tuple):
        raise ROIExtractionError("segmentation.objects harus berupa tuple.")


def _normalize_roi(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    config: ROIConfig,
) -> tuple[np.ndarray, np.ndarray]:
    source_height, source_width = image_bgr.shape[:2]
    scale = min(config.target_width / source_width, config.target_height / source_height)
    resized_width = max(1, min(config.target_width, int(round(source_width * scale))))
    resized_height = max(1, min(config.target_height, int(round(source_height * scale))))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized_image = cv2.resize(image_bgr, (resized_width, resized_height), interpolation=interpolation)
    resized_mask = cv2.resize(mask, (resized_width, resized_height), interpolation=cv2.INTER_NEAREST)

    normalized_image = np.full(
        (config.target_height, config.target_width, 3), config.padding_value, dtype=np.uint8
    )
    normalized_mask = np.zeros((config.target_height, config.target_width), dtype=np.uint8)
    offset_x = (config.target_width - resized_width) // 2
    offset_y = (config.target_height - resized_height) // 2
    normalized_image[offset_y:offset_y + resized_height, offset_x:offset_x + resized_width] = resized_image
    normalized_mask[offset_y:offset_y + resized_height, offset_x:offset_x + resized_width] = resized_mask
    return np.ascontiguousarray(normalized_image), np.ascontiguousarray(normalized_mask)


def extract_rois(
    image_bgr: np.ndarray,
    segmentation: SegmentationResult,
    config: ROIConfig = _DEFAULT_CONFIG,
) -> tuple[ROIResult, ...]:
    """Crop each valid detected candidate and create normalized image/mask pairs.

    Segmentation determines candidate boxes, but its irregular foreground mask is
    not passed to feature extraction. A full rectangular mask is used inside each
    accepted box to match the training feature builder's ground-truth ROI masks.

    Invalid or out-of-bounds candidate boxes fail closed with an explicit error;
    candidates smaller than ``min_dimension`` are skipped. No denomination is
    inferred at this stage.
    """
    if not isinstance(config, ROIConfig):
        raise ROIExtractionError("config harus berupa ROIConfig.")
    _validate_source(image_bgr, segmentation)
    image_height, image_width = image_bgr.shape[:2]
    results: list[ROIResult] = []

    for index, candidate in enumerate(segmentation.objects, start=1):
        coordinates = (candidate.x, candidate.y, candidate.width, candidate.height)
        if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in coordinates):
            raise ROIExtractionError(f"Bounding box kandidat {index} memiliki koordinat non-integer.")
        x, y, width, height = (int(value) for value in coordinates)
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            raise ROIExtractionError(f"Bounding box kandidat {index} tidak valid.")
        if x + width > image_width or y + height > image_height:
            raise ROIExtractionError(f"Bounding box kandidat {index} berada di luar batas gambar.")
        if min(width, height) < config.min_dimension:
            continue

        image_crop = np.ascontiguousarray(image_bgr[y:y + height, x:x + width].copy())
        if image_crop.size == 0:
            raise ROIExtractionError(f"ROI kandidat {index} kosong.")

        # Training uses a full-foreground mask for each annotated bounding box.
        # Use the same representation at inference so HSV, shape, GLCM and HOG
        # receive consistent masks. The segmentation mask remains responsible
        # for candidate generation, not the feature mask inside the candidate box.
        mask_crop = np.full((height, width), 255, dtype=np.uint8)
        normalized_image, normalized_mask = _normalize_roi(image_crop, mask_crop, config)
        results.append(
            ROIResult(
                index=index, x=x, y=y, width=width, height=height,
                image_bgr=image_crop, mask=mask_crop,
                normalized_image_bgr=normalized_image, normalized_mask=normalized_mask,
            )
        )
    return tuple(results)
