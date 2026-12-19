"""Legacy SVM and ResNet18 CNN classification components."""

from .prediction_validator import (
    PredictionCalibration,
    PredictionValidationError,
    ValidatedPrediction,
    calibrate_rejection_threshold,
    load_calibration,
    predict_validated,
)
from .svm_trainer import (
    DEFAULT_MODEL_PATH,
    DEFAULT_SVM_CONFIG,
    CandidateResult,
    SVMTrainingConfig,
    SVMTrainingError,
    SVMTrainingResult,
    load_trained_bundle,
    train_and_select_model,
)
from .resnet18_trainer import (
    CNNTrainingError,
    DEFAULT_RESNET18_CONFIG,
    EpochMetrics,
    ResNet18TrainingConfig,
    ResNet18TrainingResult,
    create_resnet18,
    load_resnet18_checkpoint,
    train_resnet18,
)

__all__ = [
    "DEFAULT_MODEL_PATH", "DEFAULT_SVM_CONFIG", "CandidateResult",
    "SVMTrainingConfig", "SVMTrainingError", "SVMTrainingResult",
    "load_trained_bundle", "train_and_select_model",
    "PredictionCalibration", "PredictionValidationError", "ValidatedPrediction",
    "calibrate_rejection_threshold", "load_calibration", "predict_validated",
    "CNNTrainingError", "DEFAULT_RESNET18_CONFIG", "EpochMetrics",
    "ResNet18TrainingConfig", "ResNet18TrainingResult", "create_resnet18",
    "load_resnet18_checkpoint", "train_resnet18",
]
