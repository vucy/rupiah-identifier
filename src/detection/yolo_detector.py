"""YOLO11 one-class banknote detector used before the existing ResNet18 classifier.

The detector is deliberately class-agnostic: the seven original YOLO denomination
classes are collapsed to one `banknote` class during detector dataset preparation.
ResNet18 remains responsible for denomination classification.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.detection.object_segmenter import DetectedObject, SegmentationResult


class YOLODetectionError(RuntimeError):
    """Raised when YOLO detector input, model loading, or inference fails."""


@dataclass(frozen=True, slots=True)
class YOLODetectionConfig:
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    image_size: int = 640
    max_detections: int = 100

    def __post_init__(self) -> None:
        for name, value in (("confidence_threshold", self.confidence_threshold),
                            ("iou_threshold", self.iou_threshold)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise YOLODetectionError(f"{name} harus berupa angka.")
            if not np.isfinite(value) or not 0.0 <= float(value) <= 1.0:
                raise YOLODetectionError(f"{name} harus finite dalam rentang 0..1.")
        if isinstance(self.image_size, bool) or not isinstance(self.image_size, int) or self.image_size < 32:
            raise YOLODetectionError("image_size harus integer minimal 32.")
        if isinstance(self.max_detections, bool) or not isinstance(self.max_detections, int) or self.max_detections < 1:
            raise YOLODetectionError("max_detections harus integer minimal 1.")


class YOLOBanknoteDetector:
    """Load YOLO weights once and expose detections as the legacy ROI contract."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        config: YOLODetectionConfig | None = None,
        device: str | None = None,
        model: Any | None = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.config = config or YOLODetectionConfig()
        self.device = device
        if not isinstance(self.config, YOLODetectionConfig):
            raise YOLODetectionError("config harus berupa YOLODetectionConfig.")
        if model is None:
            if not self.weights_path.is_file():
                raise YOLODetectionError(f"Checkpoint YOLO tidak ditemukan: {self.weights_path}")
            try:
                from ultralytics import YOLO
                model = YOLO(str(self.weights_path))
            except Exception as exc:
                raise YOLODetectionError(f"Gagal memuat model YOLO: {exc}") from exc
        self.model = model

    @staticmethod
    def _validate_image(image_bgr: np.ndarray) -> np.ndarray:
        if not isinstance(image_bgr, np.ndarray):
            raise YOLODetectionError("image_bgr harus berupa NumPy ndarray.")
        if image_bgr.dtype != np.uint8 or image_bgr.size == 0:
            raise YOLODetectionError("image_bgr harus berupa citra uint8 yang tidak kosong.")
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise YOLODetectionError("image_bgr harus memiliki tiga kanal BGR.")
        if min(image_bgr.shape[:2]) < 32:
            raise YOLODetectionError("Resolusi image_bgr minimal 32x32 piksel.")
        return np.ascontiguousarray(image_bgr)

    def detect(self, image_bgr: np.ndarray) -> SegmentationResult:
        image = self._validate_image(image_bgr)
        height, width = image.shape[:2]
        try:
            kwargs = {
                "source": image,
                "conf": float(self.config.confidence_threshold),
                "iou": float(self.config.iou_threshold),
                "imgsz": self.config.image_size,
                "max_det": self.config.max_detections,
                "verbose": False,
            }
            if self.device is not None:
                kwargs["device"] = self.device
            results = self.model.predict(**kwargs)
            if not isinstance(results, (list, tuple)) or len(results) != 1:
                raise YOLODetectionError("YOLO harus mengembalikan tepat satu hasil untuk satu gambar.")
            boxes = getattr(results[0], "boxes", None)
            if boxes is None:
                raise YOLODetectionError("Output YOLO tidak memiliki atribut boxes.")
            xyxy = boxes.xyxy
            confidences = boxes.conf
            if hasattr(xyxy, "detach"):
                xyxy = xyxy.detach().cpu().numpy()
            if hasattr(confidences, "detach"):
                confidences = confidences.detach().cpu().numpy()
            xyxy = np.asarray(xyxy, dtype=np.float32)
            confidences = np.asarray(confidences, dtype=np.float32)
            if xyxy.ndim != 2 or xyxy.shape[1] != 4 or confidences.shape != (xyxy.shape[0],):
                raise YOLODetectionError("Bentuk output bounding box YOLO tidak valid.")
            if not np.isfinite(xyxy).all() or not np.isfinite(confidences).all():
                raise YOLODetectionError("Output YOLO mengandung nilai non-finite.")
            objects: list[DetectedObject] = []
            mask = np.zeros((height, width), dtype=np.uint8)
            visualization = image.copy()
            for row, confidence in zip(xyxy, confidences):
                if float(confidence) < self.config.confidence_threshold:
                    continue
                x1, y1, x2, y2 = (int(round(float(v))) for v in row)
                x1, x2 = max(0, x1), min(width, x2)
                y1, y2 = max(0, y1), min(height, y2)
                box_width, box_height = x2 - x1, y2 - y1
                if box_width < 2 or box_height < 2:
                    continue
                area = float(box_width * box_height)
                item = DetectedObject(
                    x=x1, y=y1, width=box_width, height=box_height,
                    area=area, area_ratio=area / float(width * height),
                    aspect_ratio=max(box_width, box_height) / min(box_width, box_height),
                    centroid_x=x1 + box_width / 2.0,
                    centroid_y=y1 + box_height / 2.0,
                )
                objects.append(item)
                mask[y1:y2, x1:x2] = 255
                cv2.rectangle(visualization, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 0), 2)
            objects.sort(key=lambda item: (item.y, item.x))
            return SegmentationResult(
                foreground_mask=mask,
                watershed_labels=np.zeros((height, width), dtype=np.int32),
                objects=tuple(objects),
                visualization_bgr=visualization,
                threshold_value=0.0,
                polarity="yolo11",
            )
        except YOLODetectionError:
            raise
        except Exception as exc:
            raise YOLODetectionError(f"Inference YOLO gagal: {exc}") from exc
