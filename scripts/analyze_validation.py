"""Analyze class distribution and classification errors on the validation split only.

Run from the project root:
    python scripts/analyze_validation.py

This script never reads the test split, fits a model, or changes calibration.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.class_labels import YOLO_CLASS_TO_NOMINAL
from config.settings import SPLITS_DIR, SVM_MODEL_DIR
from src.classification.svm_trainer import load_trained_bundle
from src.pipeline.feature_dataset_builder import build_feature_dataset


CLASS_IDS = tuple(sorted(YOLO_CLASS_TO_NOMINAL))
CLASS_NAMES = tuple(
    f"Rp{YOLO_CLASS_TO_NOMINAL[class_id]:,}".replace(",", ".")
    for class_id in CLASS_IDS
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEFAULT_MODEL_PATH = SVM_MODEL_DIR / "rupiah_svm_pipeline.joblib"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "validation_analysis"


class ValidationAnalysisError(ValueError):
    """Raised when validation inputs or analysis artifacts are invalid."""


def count_annotation_class_distribution(split_root: str | Path) -> dict[str, Any]:
    """Count raw YOLO annotations by class without extracting image features."""
    root = Path(split_root).expanduser().resolve()
    images_dir = root / "images"
    labels_dir = root / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise ValidationAnalysisError(
            f"Split '{root}' harus memiliki folder images/ dan labels/."
        )

    image_paths = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise ValidationAnalysisError(f"Tidak ada gambar pada split: {images_dir}")

    counts = Counter({class_id: 0 for class_id in CLASS_IDS})
    annotation_count = 0
    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise ValidationAnalysisError(
                f"Label tidak ditemukan untuk '{image_path.name}': {label_path}"
            )
        try:
            lines = label_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            raise ValidationAnalysisError(
                f"Gagal membaca label '{label_path}': {exc}"
            ) from exc
        if not lines:
            raise ValidationAnalysisError(f"Label kosong untuk gambar: {image_path.name}")

        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValidationAnalysisError(
                    f"Format label '{label_path}', baris {line_number} harus memiliki 5 kolom."
                )
            try:
                class_value = float(parts[0])
            except ValueError as exc:
                raise ValidationAnalysisError(
                    f"Class ID bukan angka pada '{label_path}', baris {line_number}."
                ) from exc
            if not math.isfinite(class_value) or not class_value.is_integer():
                raise ValidationAnalysisError(
                    f"Class ID tidak valid pada '{label_path}', baris {line_number}."
                )
            class_id = int(class_value)
            if class_id not in counts:
                raise ValidationAnalysisError(
                    f"Class ID {class_id} tidak didukung pada '{label_path}', baris {line_number}."
                )
            counts[class_id] += 1
            annotation_count += 1

    missing = [class_id for class_id, count in counts.items() if count == 0]
    if missing:
        raise ValidationAnalysisError(
            f"Split '{root.name}' tidak mencakup seluruh tujuh kelas; kelas kosong: {missing}."
        )

    return {
        "image_count": len(image_paths),
        "annotation_count": annotation_count,
        "per_class": {
            f"Rp{YOLO_CLASS_TO_NOMINAL[class_id]:,}".replace(",", "."): counts[class_id]
            for class_id in CLASS_IDS
        },
    }


def _validate_validation_dataset(dataset: Any, expected_feature_count: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        features = np.asarray(dataset.features)
        labels = np.asarray(dataset.labels)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValidationAnalysisError(f"Feature dataset validation tidak valid: {exc}") from exc

    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
        raise ValidationAnalysisError("Validation features harus berupa matriks 2D tidak kosong.")
    if features.shape[1] != expected_feature_count:
        raise ValidationAnalysisError(
            f"Jumlah fitur validation ({features.shape[1]}) tidak cocok dengan model "
            f"({expected_feature_count})."
        )
    if not np.issubdtype(features.dtype, np.number) or not np.all(np.isfinite(features)):
        raise ValidationAnalysisError("Validation features harus numerik dan finite.")
    if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
        raise ValidationAnalysisError(
            "Validation labels harus 1D dan jumlahnya sama dengan baris features."
        )
    if labels.dtype.kind not in "iu" or labels.dtype.kind == "b":
        raise ValidationAnalysisError("Validation labels harus berupa integer class ID.")

    actual = set(int(value) for value in np.unique(labels))
    expected = set(CLASS_IDS)
    if actual != expected:
        raise ValidationAnalysisError(
            f"Validation harus mencakup tujuh kelas; missing={sorted(expected - actual)}, "
            f"unknown={sorted(actual - expected)}."
        )
    return np.ascontiguousarray(features, dtype=np.float32), np.ascontiguousarray(labels, dtype=np.int64)


def _atomic_write_json(payload: dict[str, Any], destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".tmp",
            prefix=f".{destination.stem}_", dir=destination.parent, delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        os.replace(temporary_path, destination)
        return destination
    except (OSError, TypeError, ValueError) as exc:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError as cleanup_exc:
                raise ValidationAnalysisError(
                    f"Gagal menulis '{destination}': {exc}; cleanup juga gagal: {cleanup_exc}"
                ) from exc
        raise ValidationAnalysisError(f"Gagal menulis report '{destination}': {exc}") from exc


def _atomic_write_confusion_matrix(matrix: np.ndarray, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", suffix=".tmp",
            prefix=f".{destination.stem}_", dir=destination.parent, delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            writer = csv.writer(handle)
            writer.writerow(["actual/predicted", *CLASS_NAMES])
            for class_name, row in zip(CLASS_NAMES, matrix, strict=True):
                writer.writerow([class_name, *(int(value) for value in row)])
        os.replace(temporary_path, destination)
        return destination
    except (OSError, csv.Error) as exc:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError as cleanup_exc:
                raise ValidationAnalysisError(
                    f"Gagal menulis confusion matrix: {exc}; cleanup juga gagal: {cleanup_exc}"
                ) from exc
        raise ValidationAnalysisError(
            f"Gagal menulis confusion matrix '{destination}': {exc}"
        ) from exc


def run_validation_analysis(
    *,
    model_path: str | Path | None = None,
    train_root: str | Path | None = None,
    valid_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Analyze a frozen model against validation ROIs and write diagnostic reports."""
    selected_model_path = Path(model_path or DEFAULT_MODEL_PATH).expanduser().resolve()
    selected_train_root = Path(train_root or (SPLITS_DIR / "train")).expanduser().resolve()
    selected_valid_root = Path(valid_root or (SPLITS_DIR / "valid")).expanduser().resolve()
    destination = Path(output_dir or DEFAULT_OUTPUT_DIR).expanduser().resolve()

    train_distribution = count_annotation_class_distribution(selected_train_root)
    valid_distribution = count_annotation_class_distribution(selected_valid_root)

    bundle = load_trained_bundle(selected_model_path)
    metadata = bundle["metadata"]
    pipeline = bundle["pipeline"]
    expected_feature_count = metadata.get("feature_count")
    if isinstance(expected_feature_count, bool) or not isinstance(expected_feature_count, int) or expected_feature_count <= 0:
        raise ValidationAnalysisError("Metadata model feature_count tidak valid.")

    dataset = build_feature_dataset(selected_valid_root, progress=progress)
    features, labels = _validate_validation_dataset(dataset, expected_feature_count)
    try:
        predictions = np.asarray(pipeline.predict(features))
    except Exception as exc:
        raise ValidationAnalysisError(f"Prediksi validation gagal: {exc}") from exc
    if predictions.ndim != 1 or predictions.shape[0] != labels.shape[0]:
        raise ValidationAnalysisError("Prediksi model harus 1D dengan jumlah sesuai validation labels.")
    if predictions.dtype.kind not in "iu" or predictions.dtype.kind == "b":
        raise ValidationAnalysisError("Prediksi model harus berupa integer class ID.")
    unknown_predictions = sorted(set(int(value) for value in np.unique(predictions)) - set(CLASS_IDS))
    if unknown_predictions:
        raise ValidationAnalysisError(
            f"Model menghasilkan class ID yang tidak didukung: {unknown_predictions}."
        )

    report = classification_report(
        labels, predictions, labels=CLASS_IDS, target_names=CLASS_NAMES,
        output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=CLASS_IDS)
    per_class = {
        class_name: {
            "precision": float(report[class_name]["precision"]),
            "recall": float(report[class_name]["recall"]),
            "f1_score": float(report[class_name]["f1-score"]),
            "support": int(report[class_name]["support"]),
            "predicted_count": int(matrix[:, class_index].sum()),
            "true_positive": int(matrix[class_index, class_index]),
            "false_positive": int(matrix[:, class_index].sum() - matrix[class_index, class_index]),
            "false_negative": int(matrix[class_index, :].sum() - matrix[class_index, class_index]),
        }
        for class_index, class_name in enumerate(CLASS_NAMES)
    }
    confusion_pairs = [
        {
            "actual": CLASS_NAMES[actual_index],
            "predicted": CLASS_NAMES[predicted_index],
            "count": int(matrix[actual_index, predicted_index]),
        }
        for actual_index in range(len(CLASS_IDS))
        for predicted_index in range(len(CLASS_IDS))
        if actual_index != predicted_index and matrix[actual_index, predicted_index] > 0
    ]
    confusion_pairs.sort(key=lambda item: (-item["count"], item["actual"], item["predicted"]))

    report_payload = {
        "task": "rupiah_banknote_denomination_classification",
        "analysis_type": "validation_error_analysis",
        "evaluation_split": "valid",
        "model_path": str(selected_model_path),
        "selected_model": metadata.get("selected_model"),
        "class_ids": list(CLASS_IDS),
        "class_names": list(CLASS_NAMES),
        "class_distribution": {
            "train_raw_annotations": train_distribution,
            "valid_raw_annotations": valid_distribution,
            "valid_feature_rois": {
                "image_count": int(dataset.image_count),
                "roi_count": int(dataset.annotation_count),
                "skipped_small_roi_count": int(dataset.skipped_annotation_count),
                "per_class": {
                    class_name: int(np.count_nonzero(labels == class_id))
                    for class_id, class_name in zip(CLASS_IDS, CLASS_NAMES, strict=True)
                },
            },
        },
        "metrics": {
            "accuracy": float(accuracy_score(labels, predictions)),
            "macro_precision": float(report["macro avg"]["precision"]),
            "macro_recall": float(report["macro avg"]["recall"]),
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "weighted_f1": float(report["weighted avg"]["f1-score"]),
            "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
            "support": int(labels.size),
        },
        "per_class": per_class,
        "top_confusions": confusion_pairs[:20],
        "confusion_matrix": matrix.tolist(),
        "notes": [
            "Metrik ini dihitung pada ground-truth ROI validation.",
            "Distribusi train/valid menghitung seluruh anotasi YOLO mentah, termasuk anotasi yang ROI-nya terlalu kecil.",
            "Model tidak di-fit ulang dan tidak ada hyperparameter atau threshold yang diubah.",
            "Split test tidak dibaca oleh skrip ini.",
        ],
    }

    report_path = _atomic_write_json(report_payload, destination / "validation_report.json")
    matrix_path = _atomic_write_confusion_matrix(
        matrix, destination / "validation_confusion_matrix.csv"
    )
    report_payload["report_path"] = str(report_path)
    report_payload["confusion_matrix_path"] = str(matrix_path)
    return report_payload


def main() -> int:
    try:
        print("Menghitung distribusi anotasi train dan validation...")
        print("Mengekstrak fitur dari validation split saja...")
        result = run_validation_analysis(
            progress=lambda current, total: print(
                f"Validation image: {current}/{total}", end="\r", flush=True
            )
        )
        metrics = result["metrics"]
        print("\nHASIL VALIDATION ERROR ANALYSIS")
        print(f"Accuracy          : {metrics['accuracy']:.4%}")
        print(f"Macro precision   : {metrics['macro_precision']:.4%}")
        print(f"Macro recall      : {metrics['macro_recall']:.4%}")
        print(f"Macro F1          : {metrics['macro_f1']:.4%}")
        print(f"Weighted F1       : {metrics['weighted_f1']:.4%}")
        print(f"Balanced accuracy : {metrics['balanced_accuracy']:.4%}")
        print(f"Jumlah ROI        : {metrics['support']}")
        print("\nDistribusi ROI validation:")
        for class_name, count in result["class_distribution"]["valid_feature_rois"]["per_class"].items():
            print(f"  {class_name:<10}: {count}")
        print("\nKesalahan klasifikasi terbanyak:")
        for item in result["top_confusions"][:10]:
            print(f"  {item['actual']} -> {item['predicted']}: {item['count']}")
        print(f"\nReport JSON       : {result['report_path']}")
        print(f"Confusion matrix  : {result['confusion_matrix_path']}")
        print("\nCATATAN: analisis hanya memakai train labels untuk distribusi dan valid split untuk evaluasi.")
        print("Model tidak dilatih ulang; split test tidak dibaca.")
        return 0
    except Exception as exc:
        print(f"Analisis validation gagal: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
