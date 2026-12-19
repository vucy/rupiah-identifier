
"""End-to-end inference using YOLO11 detection and ResNet18 classification."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config.settings import RESNET18_MODEL_DIR, YOLO_MODEL_DIR
from src.calculation.nominal_aggregator import AggregationResult
from src.classification.resnet18_predictor import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    ResNet18Prediction,
    ResNet18PredictionError,
    ResNet18Predictor,
)
from src.detection.yolo_detector import (
    YOLOBanknoteDetector,
    YOLODetectionConfig,
    YOLODetectionError,
)
from src.detection.object_segmenter import SegmentationResult
from src.preprocessing.image_preprocessor import (
    ImagePreprocessingError,
    PreprocessedImage,
    preprocess_image,
)
from src.roi.roi_extractor import ROIConfig, ROIResult, extract_rois
from src.visualization.result_visualizer import (
    VisualizationError,
    VisualizationResult,
    render_visualization,
)


class InferencePipelineError(RuntimeError):
    """Raised when a specific inference stage fails."""


DEFAULT_YOLO_CHECKPOINT = (
    YOLO_MODEL_DIR / "rupiah_yolo11n" / "weights" / "best.pt"
)
DEFAULT_RESNET18_CHECKPOINT = RESNET18_MODEL_DIR / "rupiah_resnet18.pth"


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """Complete inference outputs, retaining stage artifacts for diagnostics."""

    preprocessed: PreprocessedImage
    segmentation: SegmentationResult
    rois: tuple[ROIResult, ...]
    predictions: tuple[ResNet18Prediction, ...]
    visualization: VisualizationResult

    @property
    def aggregation(self) -> AggregationResult:
        return self.visualization.aggregation


class RupiahInferencePipeline:
    """Run preprocessing, YOLO11 detection, ROI extraction and ResNet18 inference."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        calibration_path: str | Path | None = None,
        *,
        yolo_weights_path: str | Path | None = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        device: str | torch.device | None = None,
        yolo_config: YOLODetectionConfig | None = None,
        roi_config: ROIConfig | None = None,
        detector: YOLOBanknoteDetector | None = None,
        predictor: ResNet18Predictor | None = None,
    ) -> None:
        if calibration_path is not None:
            raise InferencePipelineError(
                "ResNet18 tidak menggunakan calibration SVM; "
                "hapus argumen calibration_path."
            )

        if yolo_config is not None and not isinstance(
            yolo_config, YOLODetectionConfig
        ):
            raise InferencePipelineError(
                "yolo_config harus berupa YOLODetectionConfig."
            )

        if roi_config is not None and not isinstance(roi_config, ROIConfig):
            raise InferencePipelineError("roi_config harus berupa ROIConfig.")

        if detector is not None and not callable(
            getattr(detector, "detect", None)
        ):
            raise InferencePipelineError(
                "detector harus menyediakan method detect()."
            )

        if predictor is not None and not callable(
            getattr(predictor, "predict", None)
        ):
            raise InferencePipelineError(
                "predictor harus menyediakan method predict()."
            )

        self.model_path = Path(
            model_path or DEFAULT_RESNET18_CHECKPOINT
        )
        self.yolo_weights_path = Path(
            yolo_weights_path or DEFAULT_YOLO_CHECKPOINT
        )
        self.confidence_threshold = confidence_threshold
        self.yolo_config = yolo_config or YOLODetectionConfig()
        self.roi_config = roi_config or ROIConfig()

        try:
            self.detector = detector or YOLOBanknoteDetector(
                self.yolo_weights_path,
                config=self.yolo_config,
                device=str(device) if device is not None else None,
            )
        except YOLODetectionError as exc:
            raise InferencePipelineError(
                f"DETECTOR_INIT_ERROR: {exc}"
            ) from exc

        try:
            self.predictor = predictor or ResNet18Predictor(
                self.model_path,
                confidence_threshold=confidence_threshold,
                device=device,
            )
        except ResNet18PredictionError as exc:
            raise InferencePipelineError(
                f"CLASSIFIER_INIT_ERROR: {exc}"
            ) from exc

    def process(self, image_bgr: Any) -> InferenceResult:
        """Process one BGR image; no detections yield a valid empty result."""
        if (
            not isinstance(image_bgr, np.ndarray)
            or image_bgr.dtype != np.uint8
            or image_bgr.size == 0
            or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3
        ):
            raise InferencePipelineError(
                "INPUT_ERROR: image_bgr harus berupa NumPy ndarray "
                "citra BGR uint8 tiga kanal yang tidak kosong."
            )

        try:
            preprocessed = preprocess_image(image_bgr)
        except (
            ImagePreprocessingError,
            ValueError,
            TypeError,
            RuntimeError,
        ) as exc:
            raise InferencePipelineError(
                f"PREPROCESSING_ERROR: {exc}"
            ) from exc

        try:
            segmentation = self.detector.detect(
                preprocessed.image_bgr
            )
            if not isinstance(segmentation, SegmentationResult):
                raise TypeError(
                    "Detector harus mengembalikan SegmentationResult."
                )

            rois = extract_rois(
                preprocessed.image_bgr,
                segmentation,
                self.roi_config,
            )
        except Exception as exc:
            raise InferencePipelineError(
                f"DETECTION_OR_ROI_ERROR: {exc}"
            ) from exc

        try:
            predictions = self.predictor.predict(rois) if rois else ()
            predictions = tuple(predictions)
            if len(predictions) != len(rois):
                raise ValueError(
                    "Jumlah prediksi tidak sama dengan jumlah ROI."
                )
        except (
            ResNet18PredictionError,
            ValueError,
            TypeError,
            RuntimeError,
        ) as exc:
            raise InferencePipelineError(
                f"CLASSIFICATION_ERROR: {exc}"
            ) from exc

        try:
            visualization = render_visualization(
                preprocessed.image_bgr,
                rois,
                predictions,
            )
        except (
            VisualizationError,
            ValueError,
            TypeError,
            RuntimeError,
        ) as exc:
            raise InferencePipelineError(
                f"VISUALIZATION_ERROR: {exc}"
            ) from exc

        return InferenceResult(
            preprocessed=preprocessed,
            segmentation=segmentation,
            rois=rois,
            predictions=predictions,
            visualization=visualization,
        )
