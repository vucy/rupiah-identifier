"""Evaluate the frozen SVM classifier on the held-out test split.

Run from the project root:
    python scripts/evaluate_model.py

This evaluates denomination classification on ground-truth annotated ROIs.
It does not evaluate object detection, unknown rejection, or end-to-end amount
aggregation.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import SPLITS_DIR, SVM_MODEL_DIR
from src.evaluation.classification_evaluator import (
    ClassificationEvaluationResult,
    evaluate_classifier,
)
from src.classification.svm_trainer import load_trained_bundle
from src.pipeline.feature_dataset_builder import (
    FeatureDataset,
    build_feature_dataset,
)


DEFAULT_TEST_ROOT = SPLITS_DIR / "test"
DEFAULT_MODEL_PATH = SVM_MODEL_DIR / "rupiah_svm_pipeline.joblib"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "evaluation"


def run_test_evaluation(
    *,
    test_root: str | Path = DEFAULT_TEST_ROOT,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[FeatureDataset, ClassificationEvaluationResult]:
    """Build test ROI features and evaluate an already-trained model.

    No fitting, hyperparameter selection, or threshold calibration is performed.
    """
    try:
        bundle = load_trained_bundle(model_path)
    except Exception as exc:
        raise RuntimeError(f"Model artifact gagal dimuat: {exc}") from exc

    try:
        test_data = build_feature_dataset(test_root, progress=progress)
    except Exception as exc:
        raise RuntimeError(f"Ekstraksi fitur test gagal: {exc}") from exc

    expected_features = bundle["metadata"].get("feature_count")
    if expected_features != test_data.features.shape[1]:
        raise RuntimeError(
            "Skema fitur test tidak cocok dengan model: "
            f"test={test_data.features.shape[1]}, model={expected_features}."
        )

    try:
        result = evaluate_classifier(
            bundle["pipeline"],
            test_data.features,
            test_data.labels,
            output_dir=output_dir,
            accuracy_target=0.90,
            macro_f1_target=0.90,
        )
    except Exception as exc:
        raise RuntimeError(f"Evaluasi test gagal: {exc}") from exc

    return test_data, result


def main() -> int:
    try:
        print("Memuat model SVM yang sudah dibekukan...")
        print("Mengekstrak fitur dari split test (ground-truth ROI)...")
        test_data, result = run_test_evaluation(
            progress=lambda current, total: print(
                f"Test image: {current}/{total}", end="\r", flush=True
            )
        )
        print(
            f"\nTest: {test_data.image_count} gambar, "
            f"{test_data.annotation_count} ROI "
            f"(dilewati karena ROI terlalu kecil: "
            f"{test_data.skipped_annotation_count})"
        )
        print("\nHASIL EVALUASI TEST")
        print(f"Accuracy          : {result.accuracy:.4%}")
        print(f"Macro precision   : {result.macro_precision:.4%}")
        print(f"Macro recall      : {result.macro_recall:.4%}")
        print(f"Macro F1          : {result.macro_f1:.4%}")
        print(f"Weighted F1       : {result.weighted_f1:.4%}")
        print(f"Balanced accuracy : {result.balanced_accuracy:.4%}")
        print(f"Jumlah ROI        : {result.support}")
        print("\nTarget penerimaan:")
        print(f"Accuracy >= 90%   : {result.acceptance['accuracy_target_met']}")
        print(f"Macro F1 >= 90%   : {result.acceptance['macro_f1_target_met']}")
        print(f"Semua target      : {result.acceptance['all_targets_met']}")
        print(f"\nReport JSON       : {result.report_path}")
        print(f"Confusion matrix  : {result.confusion_matrix_path}")
        print(
            "\nCATATAN: metrik ini mengukur klasifikasi nominal pada ROI "
            "ground-truth. Metrik ini bukan evaluasi deteksi objek, unknown "
            "rejection, akurasi total nominal end-to-end, atau uji kamera."
        )
        return 0
    except Exception as exc:
        print(f"Evaluasi test gagal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
