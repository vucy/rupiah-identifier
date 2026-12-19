"""OpenCV-based banknote candidate detection and segmentation.

This module does not use the YOLO annotations as a runtime detector. It uses
thresholding, morphology, contours, and marker-controlled watershed only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np


class SegmentationError(ValueError):
    """Raised when segmentation input or configuration is invalid."""


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    """Validated parameters for foreground extraction and candidate filtering."""

    morphology_kernel: int = 7
    min_area_ratio: float = 0.008
    max_area_ratio: float = 0.92
    min_dimension: int = 24
    min_aspect_ratio: float = 1.10
    max_aspect_ratio: float = 3.20
    watershed_distance_ratio: float = 0.35

    def __post_init__(self) -> None:
        if isinstance(self.morphology_kernel, bool) or not isinstance(self.morphology_kernel, int):
            raise SegmentationError("morphology_kernel harus berupa integer.")
        if self.morphology_kernel < 3 or self.morphology_kernel % 2 == 0:
            raise SegmentationError("morphology_kernel harus ganjil dan minimal 3.")
        if isinstance(self.min_dimension, bool) or not isinstance(self.min_dimension, int):
            raise SegmentationError("min_dimension harus berupa integer.")
        if self.min_dimension < 1:
            raise SegmentationError("min_dimension harus positif.")
        for name, value in (
            ("min_area_ratio", self.min_area_ratio),
            ("max_area_ratio", self.max_area_ratio),
            ("min_aspect_ratio", self.min_aspect_ratio),
            ("max_aspect_ratio", self.max_aspect_ratio),
            ("watershed_distance_ratio", self.watershed_distance_ratio),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SegmentationError(f"{name} harus berupa angka.")
            if not np.isfinite(value):
                raise SegmentationError(f"{name} harus finite.")
        if not 0 < self.min_area_ratio < self.max_area_ratio <= 1:
            raise SegmentationError("Batas area harus memenuhi 0 < min < max <= 1.")
        if not 1 <= self.min_aspect_ratio < self.max_aspect_ratio:
            raise SegmentationError("Batas aspect ratio tidak valid.")
        if not 0 < self.watershed_distance_ratio < 1:
            raise SegmentationError("watershed_distance_ratio harus di antara 0 dan 1.")


@dataclass(frozen=True, slots=True)
class DetectedObject:
    """A segmented foreground candidate with an axis-aligned bounding box."""

    x: int
    y: int
    width: int
    height: int
    area: float
    area_ratio: float
    aspect_ratio: float
    centroid_x: float
    centroid_y: float


@dataclass(frozen=True, slots=True)
class SegmentationResult:
    """Segmentation outputs; masks are uint8 with values 0 or 255."""

    foreground_mask: np.ndarray
    watershed_labels: np.ndarray
    objects: tuple[DetectedObject, ...]
    visualization_bgr: np.ndarray
    threshold_value: float
    polarity: str


_DEFAULT_CONFIG: Final[DetectionConfig] = DetectionConfig()


def _validate_inputs(image_bgr: np.ndarray, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(image_bgr, np.ndarray) or not isinstance(gray, np.ndarray):
        raise SegmentationError("image_bgr dan gray harus berupa NumPy ndarray.")
    if image_bgr.size == 0 or gray.size == 0:
        raise SegmentationError("Input gambar tidak boleh kosong.")
    if image_bgr.dtype != np.uint8 or gray.dtype != np.uint8:
        raise SegmentationError("Input gambar harus bertipe uint8.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise SegmentationError("image_bgr harus memiliki 3 kanal BGR.")
    if gray.ndim != 2:
        raise SegmentationError("gray harus berupa citra grayscale 2D.")
    if image_bgr.shape[:2] != gray.shape:
        raise SegmentationError("Dimensi image_bgr dan gray harus sama.")
    height, width = gray.shape
    if height < 32 or width < 32:
        raise SegmentationError("Resolusi input minimal 32x32 piksel.")
    return np.ascontiguousarray(image_bgr), np.ascontiguousarray(gray)


def _make_candidate_mask(gray: np.ndarray, kernel: np.ndarray) -> tuple[np.ndarray, float, str]:
    threshold_value, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )
    candidates: list[tuple[float, np.ndarray, str]] = []
    total = float(gray.shape[0] * gray.shape[1])
    for mask, polarity in ((binary, "bright"), (cv2.bitwise_not(binary), "dark")):
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)
        ratio = float(cv2.countNonZero(cleaned)) / total
        # Prefer plausible foreground coverage, avoiding an almost-full background mask.
        coverage_penalty = abs(ratio - 0.32)
        if ratio <= 0.005 or ratio >= 0.96:
            coverage_penalty += 2.0
        candidates.append((coverage_penalty, cleaned, polarity))
    _, selected, polarity = min(candidates, key=lambda item: item[0])
    return selected, float(threshold_value), polarity


def _apply_watershed(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    config: DetectionConfig,
) -> tuple[np.ndarray, np.ndarray]:
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (config.morphology_kernel, config.morphology_kernel)
    )
    sure_background = cv2.dilate(mask, kernel, iterations=2)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    max_distance = float(distance.max())
    if max_distance <= 0:
        return mask.copy(), np.zeros(mask.shape, dtype=np.int32)

    _, sure_foreground = cv2.threshold(
        distance,
        config.watershed_distance_ratio * max_distance,
        255,
        cv2.THRESH_BINARY,
    )
    sure_foreground = np.uint8(sure_foreground)
    unknown = cv2.subtract(sure_background, sure_foreground)
    component_count, markers = cv2.connectedComponents(sure_foreground)
    if component_count <= 1:
        # A single foreground marker is valid; watershed still refines its boundary.
        markers = markers.astype(np.int32) + 1
    else:
        markers = markers.astype(np.int32) + 1
    markers[unknown == 255] = 0
    try:
        cv2.watershed(image_bgr.copy(), markers)
    except cv2.error as exc:
        raise SegmentationError(f"Watershed gagal: {exc}") from exc
    segmented = np.where(markers > 1, 255, 0).astype(np.uint8)
    # Preserve the threshold foreground where watershed leaves small boundary gaps.
    segmented = cv2.bitwise_and(segmented, mask)
    return segmented, markers


def _extract_objects(mask: np.ndarray, config: DetectionConfig) -> tuple[DetectedObject, ...]:
    height, width = mask.shape
    image_area = float(height * width)
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    objects: list[DetectedObject] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        area_ratio = area / image_area
        if area_ratio < config.min_area_ratio or area_ratio > config.max_area_ratio:
            continue
        x, y, box_width, box_height = cv2.boundingRect(contour)
        if min(box_width, box_height) < config.min_dimension:
            continue
        aspect_ratio = max(box_width, box_height) / max(1, min(box_width, box_height))
        if not config.min_aspect_ratio <= aspect_ratio <= config.max_aspect_ratio:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] > 0:
            centroid_x = moments["m10"] / moments["m00"]
            centroid_y = moments["m01"] / moments["m00"]
        else:
            centroid_x = x + box_width / 2.0
            centroid_y = y + box_height / 2.0
        objects.append(
            DetectedObject(
                x=int(x), y=int(y), width=int(box_width), height=int(box_height),
                area=area, area_ratio=area_ratio, aspect_ratio=float(aspect_ratio),
                centroid_x=float(centroid_x), centroid_y=float(centroid_y),
            )
        )
    objects.sort(key=lambda item: (item.y, item.x))
    return tuple(objects)


def segment_banknotes(
    image_bgr: np.ndarray,
    gray: np.ndarray,
    config: DetectionConfig = _DEFAULT_CONFIG,
) -> SegmentationResult:
    """Detect and segment likely banknote regions using classical OpenCV methods.

    Otsu thresholding is evaluated in both polarities. Morphological operations
    suppress small gaps/noise. Marker-controlled watershed attempts to separate
    touching foreground regions. Contours and geometric filters produce candidate
    boxes; these are candidates only and are not denomination predictions.
    """

    if not isinstance(config, DetectionConfig):
        raise SegmentationError("config harus berupa DetectionConfig.")
    bgr, gray_image = _validate_inputs(image_bgr, gray)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (config.morphology_kernel, config.morphology_kernel)
    )
    try:
        initial_mask, threshold_value, polarity = _make_candidate_mask(gray_image, kernel)
        final_mask, labels = _apply_watershed(bgr, initial_mask, config)
        objects = _extract_objects(final_mask, config)
        visualization = bgr.copy()
        for index, item in enumerate(objects, start=1):
            cv2.rectangle(
                visualization,
                (item.x, item.y),
                (item.x + item.width - 1, item.y + item.height - 1),
                (0, 255, 0),
                2,
            )
            cv2.putText(
                visualization, f"Candidate {index}",
                (item.x, max(16, item.y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (0, 255, 0), 1, cv2.LINE_AA,
            )
        return SegmentationResult(
            foreground_mask=np.ascontiguousarray(final_mask),
            watershed_labels=np.ascontiguousarray(labels),
            objects=objects,
            visualization_bgr=np.ascontiguousarray(visualization),
            threshold_value=threshold_value,
            polarity=polarity,
        )
    except SegmentationError:
        raise
    except (cv2.error, TypeError, ValueError, OverflowError) as exc:
        raise SegmentationError(f"Gagal melakukan deteksi/segmentasi: {exc}") from exc
