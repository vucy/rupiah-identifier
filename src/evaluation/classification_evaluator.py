"""Leakage-safe evaluation utilities for a frozen classifier and held-out test data."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

from config.class_labels import YOLO_CLASS_TO_NOMINAL


class ClassificationEvaluationError(ValueError):
    """Raised when test data, predictions, or evaluation artifacts are invalid."""


CLASS_IDS = tuple(sorted(YOLO_CLASS_TO_NOMINAL))
CLASS_NAMES = tuple(
    f"Rp{YOLO_CLASS_TO_NOMINAL[class_id]:,}".replace(",", ".")
    for class_id in CLASS_IDS
)


@dataclass(frozen=True, slots=True)
class ClassificationEvaluationResult:
    """Immutable evaluation result for the fixed seven-class taxonomy."""

    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    balanced_accuracy: float
    support: int
    per_class: dict[str, dict[str, float | int]]
    confusion_matrix: tuple[tuple[int, ...], ...]
    acceptance: dict[str, bool]
    report_path: Path | None
    confusion_matrix_path: Path | None

    def summary(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "weighted_f1": self.weighted_f1,
            "balanced_accuracy": self.balanced_accuracy,
            "support": self.support,
            "per_class": self.per_class,
            "confusion_matrix": [list(row) for row in self.confusion_matrix],
            "acceptance": self.acceptance,
            "report_path": str(self.report_path) if self.report_path else None,
            "confusion_matrix_path": (
                str(self.confusion_matrix_path) if self.confusion_matrix_path else None
            ),
        }


def _validate_test_data(X_test: Any, y_test: Any) -> tuple[np.ndarray, np.ndarray]:
    try:
        features = np.asarray(X_test)
        labels = np.asarray(y_test)
    except (TypeError, ValueError) as exc:
        raise ClassificationEvaluationError(f"Test data tidak dapat dikonversi: {exc}") from exc

    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
        raise ClassificationEvaluationError("X_test harus berupa matriks 2D tidak kosong.")
    if not np.issubdtype(features.dtype, np.number) or not np.all(np.isfinite(features)):
        raise ClassificationEvaluationError("X_test harus numerik dan seluruh nilainya finite.")
    if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
        raise ClassificationEvaluationError("y_test harus 1D dan jumlahnya sama dengan baris X_test.")
    if labels.dtype.kind not in "iu" or labels.dtype.kind == "b":
        raise ClassificationEvaluationError("y_test harus berisi integer class ID.")
    observed = set(int(value) for value in np.unique(labels))
    expected = set(CLASS_IDS)
    if observed != expected:
        missing = sorted(expected - observed)
        unknown = sorted(observed - expected)
        raise ClassificationEvaluationError(
            f"Test set harus mencakup tujuh kelas; missing={missing}, unknown={unknown}."
        )
    return np.ascontiguousarray(features, dtype=np.float32), np.ascontiguousarray(labels, dtype=np.int64)


def _atomic_write_json(payload: dict[str, Any], destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".tmp",
            prefix=f".{destination.stem}_", dir=destination.parent, delete=False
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
                raise ClassificationEvaluationError(
                    f"Gagal menulis '{destination}': {exc}; cleanup juga gagal: {cleanup_exc}"
                ) from exc
        raise ClassificationEvaluationError(f"Gagal menulis report '{destination}': {exc}") from exc


def _atomic_write_confusion_matrix(matrix: np.ndarray, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", suffix=".tmp",
            prefix=f".{destination.stem}_", dir=destination.parent, delete=False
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
                raise ClassificationEvaluationError(
                    f"Gagal menulis confusion matrix: {exc}; cleanup juga gagal: {cleanup_exc}"
                ) from exc
        raise ClassificationEvaluationError(
            f"Gagal menulis confusion matrix '{destination}': {exc}"
        ) from exc


def evaluate_classifier(
    estimator: Any,
    X_test: Any,
    y_test: Any,
    *,
    output_dir: str | Path | None = None,
    accuracy_target: float = 0.90,
    macro_f1_target: float = 0.90,
) -> ClassificationEvaluationResult:
    """Evaluate a frozen estimator on held-out test data without fitting or tuning it."""
    if not callable(getattr(estimator, "predict", None)):
        raise ClassificationEvaluationError("estimator harus menyediakan method predict().")
    for name, target in (("accuracy_target", accuracy_target), ("macro_f1_target", macro_f1_target)):
        if isinstance(target, bool) or not isinstance(target, (int, float)) or not np.isfinite(target):
            raise ClassificationEvaluationError(f"{name} harus berupa angka finite.")
        if not 0.0 <= float(target) <= 1.0:
            raise ClassificationEvaluationError(f"{name} harus berada pada rentang 0 sampai 1.")

    features, labels = _validate_test_data(X_test, y_test)
    expected_features = getattr(estimator, "n_features_in_", None)
    if expected_features is not None and int(expected_features) != features.shape[1]:
        raise ClassificationEvaluationError(
            f"Jumlah fitur test ({features.shape[1]}) tidak cocok dengan model ({expected_features})."
        )
    try:
        predictions = np.asarray(estimator.predict(features))
    except Exception as exc:
        raise ClassificationEvaluationError(f"Inference test gagal: {exc}") from exc
    if predictions.ndim != 1 or predictions.shape[0] != labels.shape[0]:
        raise ClassificationEvaluationError("Prediksi model harus 1D dengan jumlah sama seperti y_test.")
    if predictions.dtype.kind not in "iu" or predictions.dtype.kind == "b":
        raise ClassificationEvaluationError("Prediksi model harus berupa integer class ID.")
    unknown_predictions = sorted(set(int(value) for value in np.unique(predictions)) - set(CLASS_IDS))
    if unknown_predictions:
        raise ClassificationEvaluationError(
            f"Model menghasilkan class ID yang tidak didukung: {unknown_predictions}."
        )

    report = classification_report(
        labels, predictions, labels=CLASS_IDS, target_names=CLASS_NAMES,
        output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=CLASS_IDS)
    accuracy = float(accuracy_score(labels, predictions))
    macro_precision = float(report["macro avg"]["precision"])
    macro_recall = float(report["macro avg"]["recall"])
    macro_f1 = float(report["macro avg"]["f1-score"])
    weighted_f1 = float(report["weighted avg"]["f1-score"])
    balanced_accuracy = float(balanced_accuracy_score(labels, predictions))
    per_class = {
        class_name: {
            "precision": float(report[class_name]["precision"]),
            "recall": float(report[class_name]["recall"]),
            "f1_score": float(report[class_name]["f1-score"]),
            "support": int(report[class_name]["support"]),
        }
        for class_name in CLASS_NAMES
    }
    acceptance = {
        "accuracy_target_met": accuracy >= float(accuracy_target),
        "macro_f1_target_met": macro_f1 >= float(macro_f1_target),
        "all_targets_met": (
            accuracy >= float(accuracy_target) and macro_f1 >= float(macro_f1_target)
        ),
    }

    report_path: Path | None = None
    matrix_path: Path | None = None
    if output_dir is not None:
        destination = Path(output_dir).expanduser().resolve()
        report_payload = {
            "task": "rupiah_banknote_denomination_classification",
            "evaluation_split": "test",
            "class_ids": list(CLASS_IDS),
            "class_names": list(CLASS_NAMES),
            "metrics": {
                "accuracy": accuracy,
                "macro_precision": macro_precision,
                "macro_recall": macro_recall,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "balanced_accuracy": balanced_accuracy,
                "support": int(labels.size),
            },
            "per_class": per_class,
            "acceptance_targets": {
                "accuracy": float(accuracy_target),
                "macro_f1": float(macro_f1_target),
                **acceptance,
            },
            "confusion_matrix": matrix.tolist(),
        }
        report_path = _atomic_write_json(report_payload, destination / "classification_report.json")
        matrix_path = _atomic_write_confusion_matrix(
            matrix, destination.parent / "confusion_matrix" / "confusion_matrix.csv"
        )

    return ClassificationEvaluationResult(
        accuracy=accuracy,
        macro_precision=macro_precision,
        macro_recall=macro_recall,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        balanced_accuracy=balanced_accuracy,
        support=int(labels.size),
        per_class=per_class,
        confusion_matrix=tuple(tuple(int(value) for value in row) for row in matrix),
        acceptance=acceptance,
        report_path=report_path,
        confusion_matrix_path=matrix_path,
    )
