"""Application-wide settings and project paths."""
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "Sistem Identifikasi Jumlah Nominal Uang Kertas Rupiah Berdasarkan Citra"
APP_VERSION = "0.1.0"
SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
MIN_IMAGE_WIDTH = 32
MIN_IMAGE_HEIGHT = 32
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
MANIFESTS_DIR = DATA_DIR / "manifests"
YOLO_DETECTION_DATA_DIR = DATA_DIR / "yolo_detection"
MODELS_DIR = PROJECT_ROOT / "models"
SVM_MODEL_DIR = MODELS_DIR / "svm_model"
RESNET18_MODEL_DIR = MODELS_DIR / "resnet18_model"
YOLO_MODEL_DIR = MODELS_DIR / "yolo11_model"
FEATURE_SCALER_DIR = MODELS_DIR / "feature_scaler"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
EVALUATION_DIR = ARTIFACTS_DIR / "evaluation"
CONFUSION_MATRIX_DIR = ARTIFACTS_DIR / "confusion_matrix"
LOGS_DIR = ARTIFACTS_DIR / "logs"
ALL_REQUIRED_DIRECTORIES = (
    RAW_DATA_DIR, PROCESSED_DATA_DIR, SPLITS_DIR, MANIFESTS_DIR,
    SVM_MODEL_DIR, RESNET18_MODEL_DIR, YOLO_MODEL_DIR, FEATURE_SCALER_DIR,
    EVALUATION_DIR, CONFUSION_MATRIX_DIR, LOGS_DIR,
)
