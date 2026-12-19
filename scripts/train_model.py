"""Extract ground-truth features and train/calibrate the SVM model.

Run from the project root after Stage 3 dataset splitting:
    python scripts/train_model.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import SPLITS_DIR, SVM_MODEL_DIR
from src.classification.prediction_validator import calibrate_rejection_threshold
from src.classification.svm_trainer import train_and_select_model
from src.features.feature_extractor import get_feature_metadata
from src.pipeline.feature_dataset_builder import build_feature_dataset


def main() -> int:
    try:
        train_root = SPLITS_DIR / "train"
        valid_root = SPLITS_DIR / "valid"
        print("Mengekstrak fitur train dari anotasi ground-truth...")
        train = build_feature_dataset(
            train_root,
            progress=lambda current, total: print(
                f"Train image: {current}/{total}", end="\\r", flush=True
            ),
        )
        print(
            f"\nTrain: {train.image_count} gambar, {train.annotation_count} ROI "
            f"(dilewati karena ROI terlalu kecil: {train.skipped_annotation_count})"
        )
        print("Mengekstrak fitur validation...")
        valid = build_feature_dataset(
            valid_root,
            progress=lambda current, total: print(
                f"Validation image: {current}/{total}", end="\\r", flush=True
            ),
        )
        print(
            f"\nValidation: {valid.image_count} gambar, {valid.annotation_count} ROI "
            f"(dilewati karena ROI terlalu kecil: {valid.skipped_annotation_count})"
        )
        SVM_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = SVM_MODEL_DIR / "rupiah_svm_pipeline.joblib"
        result = train_and_select_model(
            train.features, train.labels,
            valid.features, valid.labels,
            feature_metadata=get_feature_metadata(),
            artifact_path=model_path,
        )
        print("Model terpilih:", result.summary())
        calibration_path = SVM_MODEL_DIR / "prediction_calibration.json"
        calibration = calibrate_rejection_threshold(
            model_path, valid.features, valid.labels, output_path=calibration_path
        )
        print("Calibration:", calibration.to_dict())
        print("Training dan calibration selesai.")
        return 0
    except Exception as exc:
        print(f"Training gagal: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
