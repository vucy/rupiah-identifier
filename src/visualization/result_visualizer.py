"""OpenCV visualizations for banknote detection, ROI classification and totals."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Any

import cv2
import numpy as np

from config.class_labels import SUPPORTED_NOMINALS
from src.calculation.nominal_aggregator import (
    AggregationResult,
    NominalAggregationError,
    aggregate_nominals,
)
from src.roi.roi_extractor import ROIResult


class VisualizationError(ValueError):
    """Raised when visualization inputs are invalid or inconsistent."""


@dataclass(frozen=True, slots=True)
class VisualizationResult:
    """Rendered outputs in OpenCV BGR format."""

    annotated_image_bgr: np.ndarray
    roi_montage_bgr: np.ndarray
    summary_panel_bgr: np.ndarray
    aggregation: AggregationResult


def _validate_image(image_bgr: Any) -> np.ndarray:
    if not isinstance(image_bgr, np.ndarray):
        raise VisualizationError("image_bgr harus berupa NumPy ndarray.")
    if image_bgr.size == 0 or image_bgr.dtype != np.uint8:
        raise VisualizationError("image_bgr harus berupa citra uint8 yang tidak kosong.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise VisualizationError("image_bgr harus memiliki tiga kanal BGR.")
    if image_bgr.shape[0] < 1 or image_bgr.shape[1] < 1:
        raise VisualizationError("Dimensi image_bgr tidak valid.")
    return np.ascontiguousarray(image_bgr)


def _validate_prediction_contract(prediction: Any, index: int) -> None:
    required = ("class_id", "nominal", "recognized")
    if any(not hasattr(prediction, field) for field in required):
        raise VisualizationError(f"Prediksi ke-{index} tidak memenuhi kontrak prediksi.")
    if not isinstance(prediction.recognized, bool):
        raise VisualizationError(f"recognized pada prediksi ke-{index} harus boolean.")
    if not prediction.recognized and (
        prediction.class_id is not None or prediction.nominal is not None
    ):
        raise VisualizationError(f"Prediksi UNKNOWN ke-{index} harus memiliki class_id/nominal None.")


def _validate_inputs(
    image_bgr: np.ndarray,
    rois: Sequence[ROIResult],
    predictions: Sequence[Any],
) -> tuple[np.ndarray, tuple[ROIResult, ...], tuple[Any, ...]]:
    image = _validate_image(image_bgr)
    if isinstance(rois, (str, bytes)) or isinstance(predictions, (str, bytes)):
        raise VisualizationError("rois dan predictions harus berupa sequence.")
    try:
        roi_items = tuple(rois)
        prediction_items = tuple(predictions)
    except TypeError as exc:
        raise VisualizationError("rois dan predictions harus iterable.") from exc
    if len(roi_items) != len(prediction_items):
        raise VisualizationError("Jumlah ROI harus sama dengan jumlah hasil prediksi.")
    height, width = image.shape[:2]
    for index, (roi, prediction) in enumerate(zip(roi_items, prediction_items)):
        if not isinstance(roi, ROIResult):
            raise VisualizationError(f"ROI ke-{index} bukan ROIResult.")
        _validate_prediction_contract(prediction, index)
        if (roi.x < 0 or roi.y < 0 or roi.width <= 0 or roi.height <= 0
                or roi.x + roi.width > width or roi.y + roi.height > height):
            raise VisualizationError(f"Koordinat ROI ke-{index} berada di luar citra.")
        if roi.image_bgr.shape != (roi.height, roi.width, 3):
            raise VisualizationError(f"Dimensi crop ROI ke-{index} tidak konsisten.")
        if roi.mask.shape != (roi.height, roi.width):
            raise VisualizationError(f"Dimensi mask ROI ke-{index} tidak konsisten.")
    return image, roi_items, prediction_items


def _format_rupiah(value: int) -> str:
    return f"Rp{value:,}".replace(",", ".")


def _draw_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    left = max(0, min(x, image.shape[1] - text_width - 8))
    top = max(text_height + baseline + 8, y)
    top = min(top, image.shape[0] - 1)
    cv2.rectangle(
        image,
        (left, max(0, top - text_height - baseline - 8)),
        (min(image.shape[1] - 1, left + text_width + 8), top + 3),
        color,
        thickness=cv2.FILLED,
    )
    cv2.putText(
        image, text, (left + 4, top - baseline - 2),
        font, scale, (255, 255, 255), thickness, cv2.LINE_AA,
    )


def _render_annotated(
    image: np.ndarray,
    rois: tuple[ROIResult, ...],
    predictions: tuple[Any, ...],
) -> np.ndarray:
    output = image.copy()
    for roi, prediction in zip(rois, predictions):
        color = (0, 180, 0) if prediction.recognized else (0, 140, 255)
        mask = roi.mask > 0
        if np.any(mask):
            tint = np.zeros_like(output)
            tint[roi.y:roi.y + roi.height, roi.x:roi.x + roi.width][mask] = color
            output = cv2.addWeighted(output, 1.0, tint, 0.22, 0.0)
        cv2.rectangle(
            output,
            (roi.x, roi.y),
            (roi.x + roi.width - 1, roi.y + roi.height - 1),
            color,
            2,
        )
        label = _format_rupiah(prediction.nominal) if prediction.recognized else "UNKNOWN"
        _draw_label(output, label, roi.x, max(18, roi.y), color)
    return np.ascontiguousarray(output)


def _render_roi_montage(
    rois: tuple[ROIResult, ...],
    predictions: tuple[Any, ...],
    *,
    tile_width: int = 240,
    tile_height: int = 140,
    columns: int = 2,
) -> np.ndarray:
    if not rois:
        empty = np.full((tile_height, tile_width, 3), 245, dtype=np.uint8)
        cv2.putText(
            empty, "Tidak ada ROI", (18, tile_height // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 80, 80), 2, cv2.LINE_AA,
        )
        return empty

    rows = (len(rois) + columns - 1) // columns
    montage = np.full((rows * tile_height, columns * tile_width, 3), 238, dtype=np.uint8)
    for index, (roi, prediction) in enumerate(zip(rois, predictions)):
        row, column = divmod(index, columns)
        x0, y0 = column * tile_width, row * tile_height
        available_height = tile_height - 30
        scale = min((tile_width - 12) / roi.width, available_height / roi.height)
        resized_width = max(1, int(round(roi.width * scale)))
        resized_height = max(1, int(round(roi.height * scale)))
        resized = cv2.resize(
            roi.image_bgr, (resized_width, resized_height),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
        px = x0 + (tile_width - resized_width) // 2
        py = y0 + 4 + (available_height - resized_height) // 2
        montage[py:py + resized_height, px:px + resized_width] = resized
        color = (0, 150, 0) if prediction.recognized else (0, 120, 230)
        label = _format_rupiah(prediction.nominal) if prediction.recognized else "UNKNOWN"
        cv2.putText(
            montage, f"ROI {roi.index}: {label}", (x0 + 8, y0 + tile_height - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA,
        )
    return np.ascontiguousarray(montage)


def _render_summary(aggregation: AggregationResult, *, width: int = 420) -> np.ndarray:
    line_height = 34
    height = 70 + len(SUPPORTED_NOMINALS) * line_height + 3 * line_height + 20
    panel = np.full((height, width, 3), 248, dtype=np.uint8)
    cv2.putText(
        panel, "RINGKASAN HASIL", (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (35, 35, 35), 2, cv2.LINE_AA,
    )
    y = 76
    by_nominal = {item.nominal: item for item in aggregation.counts}
    for nominal in SUPPORTED_NOMINALS:
        item = by_nominal[nominal]
        line = f"{_format_rupiah(nominal)}  x {item.count}  =  {_format_rupiah(item.subtotal)}"
        cv2.putText(
            panel, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.48, (45, 45, 45), 1, cv2.LINE_AA,
        )
        y += line_height
    cv2.line(panel, (16, y - 12), (width - 16, y - 12), (170, 170, 170), 1)
    cv2.putText(
        panel, f"Lembar dikenali: {aggregation.total_count}", (18, y + 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (35, 35, 35), 2, cv2.LINE_AA,
    )
    cv2.putText(
        panel, f"Unknown: {aggregation.unknown_count}", (18, y + 44),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 110, 210), 2, cv2.LINE_AA,
    )
    cv2.putText(
        panel, f"TOTAL: {_format_rupiah(aggregation.total_nominal)}", (18, y + 78),
        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 100, 0), 2, cv2.LINE_AA,
    )
    return np.ascontiguousarray(panel)


def render_visualization(
    image_bgr: np.ndarray,
    rois: Sequence[ROIResult],
    predictions: Sequence[Any],
) -> VisualizationResult:
    """Render annotated source, ROI contact sheet and nominal summary."""
    image, roi_items, prediction_items = _validate_inputs(image_bgr, rois, predictions)
    try:
        aggregation = aggregate_nominals(prediction_items)
        annotated = _render_annotated(image, roi_items, prediction_items)
        montage = _render_roi_montage(roi_items, prediction_items)
        summary = _render_summary(aggregation)
    except (cv2.error, ValueError, TypeError, OverflowError, NominalAggregationError) as exc:
        raise VisualizationError(f"Gagal membuat visualisasi: {exc}") from exc
    return VisualizationResult(annotated, montage, summary, aggregation)
