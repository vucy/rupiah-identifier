"""ResNet18 ROI inference with training-compatible preprocessing and UNKNOWN rejection."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from PIL import Image

from config.class_labels import YOLO_CLASS_TO_NOMINAL
from config.settings import RESNET18_MODEL_DIR
from src.pipeline.cnn_dataset_builder import build_roi_transform
from src.classification.resnet18_trainer import CNNTrainingError, load_resnet18_checkpoint
from src.roi.roi_extractor import ROIResult


DEFAULT_RESNET18_CHECKPOINT = RESNET18_MODEL_DIR / "rupiah_resnet18.pth"
DEFAULT_CONFIDENCE_THRESHOLD = 0.70


class ResNet18PredictionError(RuntimeError):
    """Raised when ResNet18 ROI prediction input or execution is invalid."""


@dataclass(frozen=True, slots=True)
class ResNet18Prediction:
    """One prediction record compatible with nominal aggregation and visualization."""

    class_id: int | None
    nominal: int | None
    confidence: float
    recognized: bool

    @property
    def decision_score(self) -> float:
        """Compatibility accessor for older UI code that displays decision_score."""
        return self.confidence


def _validate_threshold(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ResNet18PredictionError("confidence_threshold harus berupa angka.")
    threshold = float(value)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ResNet18PredictionError("confidence_threshold harus finite dalam rentang 0..1.")
    return threshold


class ResNet18Predictor:
    """Load one checkpoint once and classify a sequence of extracted banknote ROIs."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        device: str | torch.device | None = None,
        batch_size: int = 16,
    ) -> None:
        self.confidence_threshold = _validate_threshold(confidence_threshold)
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ResNet18PredictionError("batch_size harus integer minimal 1.")

        self.checkpoint_path = Path(checkpoint_path or DEFAULT_RESNET18_CHECKPOINT)
        try:
            selected_device = torch.device(
                device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            if selected_device.type == "cuda" and not torch.cuda.is_available():
                raise ResNet18PredictionError("CUDA diminta tetapi tidak tersedia.")
            self.device = selected_device
            self.model, payload = load_resnet18_checkpoint(
                self.checkpoint_path, device=self.device
            )
            input_size = payload.get("input_size", 224)
            if isinstance(input_size, bool) or not isinstance(input_size, int) or input_size < 32:
                raise ResNet18PredictionError("Metadata input_size checkpoint tidak valid.")
            normalization = payload.get("normalization")
            expected_normalization = {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            }
            if normalization != expected_normalization:
                raise ResNet18PredictionError(
                    "Metadata normalisasi checkpoint tidak cocok dengan preprocessing training."
                )
            self.input_size = input_size
            self.transform = build_roi_transform(training=False, input_size=input_size)
            self.batch_size = batch_size
            self.model.eval()
        except ResNet18PredictionError:
            raise
        except (CNNTrainingError, OSError, RuntimeError, ValueError, TypeError) as exc:
            raise ResNet18PredictionError(
                f"Gagal memuat ResNet18 checkpoint '{self.checkpoint_path}': {exc}"
            ) from exc

    def _roi_to_tensor(self, roi: ROIResult, index: int) -> torch.Tensor:
        if not isinstance(roi, ROIResult):
            raise ResNet18PredictionError(f"ROI ke-{index} harus berupa ROIResult.")
        image = roi.image_bgr
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.size == 0
            or image.ndim != 3
            or image.shape[2] != 3
        ):
            raise ResNet18PredictionError(f"Crop ROI ke-{index} bukan citra BGR uint8 yang valid.")
        if image.shape[:2] != (roi.height, roi.width):
            raise ResNet18PredictionError(f"Dimensi crop ROI ke-{index} tidak konsisten.")
        try:
            rgb = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)
            tensor = self.transform(pil_image)
        except Exception as exc:
            raise ResNet18PredictionError(
                f"Gagal melakukan preprocessing ROI ke-{index}: {exc}"
            ) from exc
        if (
            not isinstance(tensor, torch.Tensor)
            or tuple(tensor.shape) != (3, self.input_size, self.input_size)
            or not torch.isfinite(tensor).all().item()
        ):
            raise ResNet18PredictionError(f"Tensor ROI ke-{index} tidak valid.")
        return tensor

    def predict(self, rois: Sequence[ROIResult]) -> tuple[ResNet18Prediction, ...]:
        """Classify ROIs in batches; max-softmax below threshold becomes UNKNOWN."""
        if isinstance(rois, (str, bytes)) or rois is None:
            raise ResNet18PredictionError("rois harus berupa sequence ROIResult.")
        try:
            roi_items = tuple(rois)
        except TypeError as exc:
            raise ResNet18PredictionError("rois harus iterable.") from exc
        if not roi_items:
            return ()

        tensors = [self._roi_to_tensor(roi, index) for index, roi in enumerate(roi_items)]
        output: list[ResNet18Prediction] = []
        try:
            with torch.inference_mode():
                for start in range(0, len(tensors), self.batch_size):
                    batch = torch.stack(tensors[start:start + self.batch_size]).to(self.device)
                    logits = self.model(batch)
                    if (
                        not isinstance(logits, torch.Tensor)
                        or logits.ndim != 2
                        or tuple(logits.shape) != (batch.shape[0], len(YOLO_CLASS_TO_NOMINAL))
                        or not torch.isfinite(logits).all().item()
                    ):
                        raise ResNet18PredictionError(
                            "Output ResNet18 harus berupa logits finite berukuran batch x 7."
                        )
                    probabilities = torch.softmax(logits.float(), dim=1)
                    confidences, class_ids = torch.max(probabilities, dim=1)
                    for confidence_tensor, class_tensor in zip(confidences, class_ids):
                        confidence = float(confidence_tensor.item())
                        class_id = int(class_tensor.item())
                        if confidence < self.confidence_threshold:
                            output.append(ResNet18Prediction(None, None, confidence, False))
                        else:
                            output.append(
                                ResNet18Prediction(
                                    class_id,
                                    int(YOLO_CLASS_TO_NOMINAL[class_id]),
                                    confidence,
                                    True,
                                )
                            )
        except ResNet18PredictionError:
            raise
        except (RuntimeError, ValueError, TypeError, OSError) as exc:
            raise ResNet18PredictionError(f"Inference ResNet18 gagal: {exc}") from exc

        if len(output) != len(roi_items):
            raise ResNet18PredictionError("Jumlah hasil prediksi tidak sama dengan jumlah ROI.")
        return tuple(output)
