"""Validation-set calibration and safe SVM prediction with unknown rejection."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from config.class_labels import YOLO_CLASS_TO_NOMINAL
from .svm_trainer import SVMTrainingError, load_trained_bundle


UNKNOWN_CLASS_ID = -1


class PredictionValidationError(ValueError):
    """Raised when calibration data or prediction inputs violate the contract."""


@dataclass(frozen=True, slots=True)
class PredictionCalibration:
    threshold: float
    validation_macro_f1: float
    validation_coverage: float
    sample_count: int
    model_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ValidatedPrediction:
    class_id: int | None
    nominal: int | None
    decision_score: float
    recognized: bool


def _validate_features(name: str, features: Any, expected_count: int) -> np.ndarray:
    matrix = np.asarray(features)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] != expected_count:
        raise PredictionValidationError(
            f"{name} harus berupa matriks 2D tidak kosong dengan {expected_count} fitur."
        )
    if not np.issubdtype(matrix.dtype, np.number) or not np.all(np.isfinite(matrix)):
        raise PredictionValidationError(f"{name} harus numerik dan seluruh nilainya finite.")
    return np.ascontiguousarray(matrix, dtype=np.float32)


def _validate_labels(labels: Any, sample_count: int) -> np.ndarray:
    target = np.asarray(labels)
    if target.ndim != 1 or target.shape[0] != sample_count or target.dtype.kind not in "iu":
        raise PredictionValidationError("y_valid harus berupa integer class ID 1D sesuai jumlah sampel.")
    expected = set(YOLO_CLASS_TO_NOMINAL)
    actual = set(int(value) for value in np.unique(target))
    if actual != expected:
        raise PredictionValidationError(
            f"Validation harus mencakup seluruh tujuh kelas; kelas ditemukan: {sorted(actual)}."
        )
    return target.astype(np.int64, copy=False)


def _model_fingerprint(bundle: dict[str, Any]) -> str:
    metadata = bundle["metadata"]
    payload = {
        "pipeline_hash": joblib.hash(bundle["pipeline"]),
        "feature_count": metadata.get("feature_count"),
        "feature_metadata": metadata.get("feature_metadata"),
        "selected_model": metadata.get("selected_model"),
        "scikit_learn_version": metadata.get("scikit_learn_version"),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def calibrate_rejection_threshold(
    model_path: str | Path,
    X_valid: Any,
    y_valid: Any,
    *,
    output_path: str | Path | None = None,
) -> PredictionCalibration:
    """Choose a max-OVR decision-score threshold using validation data only.

    A sample is rejected as unknown when its maximum class decision score is
    strictly below the threshold. Decision scores are margins, not probabilities.
    Macro-F1 is maximized; ties prefer higher coverage, then the lower threshold.
    """
    try:
        bundle = load_trained_bundle(model_path)
    except SVMTrainingError as exc:
        raise PredictionValidationError(str(exc)) from exc
    pipeline = bundle["pipeline"]
    classifier = pipeline.named_steps.get("classifier")
    if not hasattr(classifier, "decision_function"):
        raise PredictionValidationError("Model classifier tidak menyediakan decision_function.")
    expected_count = int(bundle["metadata"]["feature_count"])
    features = _validate_features("X_valid", X_valid, expected_count)
    labels = _validate_labels(y_valid, features.shape[0])
    try:
        scores = np.asarray(pipeline.decision_function(features), dtype=np.float64)
    except (ValueError, TypeError, FloatingPointError) as exc:
        raise PredictionValidationError(f"Gagal menghitung decision score validation: {exc}") from exc
    classes = np.asarray(classifier.classes_)
    expected_classes = np.asarray(sorted(YOLO_CLASS_TO_NOMINAL), dtype=classes.dtype)
    if scores.ndim != 2 or scores.shape != (features.shape[0], len(expected_classes)):
        raise PredictionValidationError("Bentuk decision score model tidak sesuai klasifikasi tujuh kelas.")
    if not np.array_equal(classes, expected_classes) or not np.all(np.isfinite(scores)):
        raise PredictionValidationError("Kelas model atau decision score tidak valid.")

    best: tuple[float, float, float] | None = None
    best_threshold = float("-inf")
    max_scores = scores.max(axis=1)
    candidates = np.concatenate((np.asarray([np.nextafter(max_scores.min(), -np.inf)]), np.unique(max_scores)))
    for threshold in candidates:
        predictions = classes[scores.argmax(axis=1)].astype(np.int64)
        predictions = predictions.copy()
        predictions[max_scores < threshold] = UNKNOWN_CLASS_ID
        macro_f1 = float(f1_score(
            labels, predictions, labels=sorted(YOLO_CLASS_TO_NOMINAL),
            average="macro", zero_division=0,
        ))
        coverage = float(np.mean(predictions != UNKNOWN_CLASS_ID))
        # Maximize F1, then coverage; lower threshold is the deterministic final tie-break.
        rank = (macro_f1, coverage, -float(threshold))
        if best is None or rank > best:
            best = rank
            best_threshold = float(threshold)

    calibration = PredictionCalibration(
        threshold=best_threshold,
        validation_macro_f1=float(best[0]),
        validation_coverage=float(best[1]),
        sample_count=int(features.shape[0]),
        model_fingerprint=_model_fingerprint(bundle),
    )
    if output_path is not None:
        _persist_calibration(calibration, Path(output_path))
    return calibration


def _persist_calibration(calibration: PredictionCalibration, destination: Path) -> Path:
    destination = destination.expanduser().resolve()
    temporary_path: Path | None = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".tmp", prefix=f".{destination.stem}_",
            dir=destination.parent, delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(calibration.to_dict(), temporary, ensure_ascii=False, indent=2, allow_nan=False)
            temporary.write("\n")
        os.replace(temporary_path, destination)
        return destination
    except (OSError, TypeError, ValueError) as exc:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError as cleanup_exc:
                raise PredictionValidationError(
                    f"Gagal menyimpan calibration: {exc}; cleanup gagal: {cleanup_exc}"
                ) from exc
        raise PredictionValidationError(f"Gagal menyimpan calibration '{destination}': {exc}") from exc


def load_calibration(path: str | Path, model_path: str | Path) -> PredictionCalibration:
    source = Path(path).expanduser().resolve()
    try:
        with source.open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
        bundle = load_trained_bundle(model_path)
        calibration = PredictionCalibration(
            threshold=float(raw["threshold"]),
            validation_macro_f1=float(raw["validation_macro_f1"]),
            validation_coverage=float(raw["validation_coverage"]),
            sample_count=int(raw["sample_count"]),
            model_fingerprint=str(raw["model_fingerprint"]),
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, SVMTrainingError) as exc:
        raise PredictionValidationError(f"Calibration tidak dapat dimuat: {exc}") from exc
    numeric = (calibration.threshold, calibration.validation_macro_f1, calibration.validation_coverage)
    if (not all(np.isfinite(value) for value in numeric) or calibration.sample_count <= 0
            or not 0.0 <= calibration.validation_macro_f1 <= 1.0
            or not 0.0 <= calibration.validation_coverage <= 1.0):
        raise PredictionValidationError("Isi calibration memiliki nilai di luar batas yang valid.")
    if calibration.model_fingerprint != _model_fingerprint(bundle):
        raise PredictionValidationError("Calibration tidak cocok dengan model artifact yang digunakan.")
    return calibration


def predict_validated(
    pipeline: Pipeline,
    features: Any,
    calibration: PredictionCalibration,
) -> tuple[ValidatedPrediction, ...]:
    """Predict denominations and reject low-margin inputs as unrecognized."""
    if not isinstance(pipeline, Pipeline) or not isinstance(calibration, PredictionCalibration):
        raise PredictionValidationError("pipeline atau calibration memiliki tipe yang tidak valid.")
    if not np.isfinite(calibration.threshold):
        raise PredictionValidationError("Threshold calibration harus finite.")
    classifier = pipeline.named_steps.get("classifier")
    if classifier is None or not hasattr(classifier, "decision_function"):
        raise PredictionValidationError("Pipeline tidak memiliki classifier dengan decision_function.")
    expected_count = getattr(pipeline.named_steps.get("scaler"), "n_features_in_", None)
    if not isinstance(expected_count, (int, np.integer)):
        raise PredictionValidationError("Pipeline scaler belum di-fit atau tidak valid.")
    matrix = _validate_features("features", features, int(expected_count))
    classes = np.asarray(classifier.classes_)
    if not np.array_equal(classes, np.asarray(sorted(YOLO_CLASS_TO_NOMINAL), dtype=classes.dtype)):
        raise PredictionValidationError("Pipeline tidak mencakup seluruh tujuh kelas yang didukung.")
    try:
        scores = np.asarray(pipeline.decision_function(matrix), dtype=np.float64)
    except (ValueError, TypeError, FloatingPointError) as exc:
        raise PredictionValidationError(f"Prediksi gagal: {exc}") from exc
    if scores.shape != (matrix.shape[0], len(classes)) or not np.all(np.isfinite(scores)):
        raise PredictionValidationError("Decision score hasil prediksi tidak valid.")
    output: list[ValidatedPrediction] = []
    for row in scores:
        index = int(np.argmax(row))
        score = float(row[index])
        if score < calibration.threshold:
            output.append(ValidatedPrediction(None, None, score, False))
        else:
            class_id = int(classes[index])
            output.append(ValidatedPrediction(
                class_id, int(YOLO_CLASS_TO_NOMINAL[class_id]), score, True,
            ))
    return tuple(output)
