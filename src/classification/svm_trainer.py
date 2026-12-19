"""Leakage-safe SVM training and validation-based model selection."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

import joblib
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config.class_labels import YOLO_CLASS_TO_NOMINAL
from config.settings import SVM_MODEL_DIR


class SVMTrainingError(ValueError):
    """Raised when training data, validation data, or model persistence is invalid."""


@dataclass(frozen=True, slots=True)
class SVMTrainingConfig:
    """Candidate hyperparameters; selection is based only on validation metrics."""

    kernels: tuple[str, ...] = ("rbf", "linear")
    c_values: tuple[float, ...] = (0.1, 1.0, 10.0)
    rbf_gamma: str = "scale"
    random_state: int = 42
    class_weight: str = "balanced"

    def __post_init__(self) -> None:
        if not isinstance(self.kernels, tuple) or not self.kernels:
            raise SVMTrainingError("kernels harus berupa tuple yang tidak kosong.")
        if any(kernel not in ("rbf", "linear") for kernel in self.kernels):
            raise SVMTrainingError("Kernel yang didukung hanya 'rbf' dan 'linear'.")
        if len(set(self.kernels)) != len(self.kernels):
            raise SVMTrainingError("Daftar kernels tidak boleh duplikat.")
        if not isinstance(self.c_values, tuple) or not self.c_values:
            raise SVMTrainingError("c_values harus berupa tuple yang tidak kosong.")
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not np.isfinite(value) or value <= 0 for value in self.c_values):
            raise SVMTrainingError("Setiap nilai C harus berupa angka finite dan positif.")
        if self.rbf_gamma != "scale":
            raise SVMTrainingError("rbf_gamma pada tahap ini harus bernilai 'scale'.")
        if isinstance(self.random_state, bool) or not isinstance(self.random_state, int):
            raise SVMTrainingError("random_state harus berupa integer.")
        if self.class_weight != "balanced":
            raise SVMTrainingError("class_weight pada tahap ini harus 'balanced'.")


DEFAULT_SVM_CONFIG = SVMTrainingConfig()
DEFAULT_MODEL_PATH = SVM_MODEL_DIR / "rupiah_svm_pipeline.joblib"


@dataclass(frozen=True, slots=True)
class CandidateResult:
    kernel: str
    c_value: float
    validation_accuracy: float
    validation_macro_f1: float
    validation_balanced_accuracy: float


@dataclass(frozen=True, slots=True)
class SVMTrainingResult:
    best_pipeline: Pipeline
    best_kernel: str
    best_c: float
    validation_accuracy: float
    validation_macro_f1: float
    validation_balanced_accuracy: float
    candidates: tuple[CandidateResult, ...]
    artifact_path: Path | None

    def summary(self) -> dict[str, Any]:
        return {
            "best_kernel": self.best_kernel,
            "best_c": self.best_c,
            "validation_accuracy": self.validation_accuracy,
            "validation_macro_f1": self.validation_macro_f1,
            "validation_balanced_accuracy": self.validation_balanced_accuracy,
            "candidate_count": len(self.candidates),
            "artifact_path": str(self.artifact_path) if self.artifact_path else None,
        }


def _validate_matrix(name: str, features: Any, labels: Any) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(features)
    target = np.asarray(labels)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise SVMTrainingError(f"{name} features harus berupa matriks 2D tidak kosong.")
    if not np.issubdtype(matrix.dtype, np.number) or not np.all(np.isfinite(matrix)):
        raise SVMTrainingError(f"{name} features harus numerik dan seluruh nilainya finite.")
    if target.ndim != 1 or target.shape[0] != matrix.shape[0]:
        raise SVMTrainingError(f"{name} labels harus 1D dan jumlahnya sama dengan baris features.")
    if target.dtype.kind not in "iu" or target.dtype.kind == "b":
        raise SVMTrainingError(f"{name} labels harus berupa integer class ID.")
    supported = set(YOLO_CLASS_TO_NOMINAL)
    actual = set(int(value) for value in np.unique(target))
    if not actual.issubset(supported):
        raise SVMTrainingError(f"{name} memuat class ID yang tidak didukung: {sorted(actual - supported)}.")
    if actual != supported:
        missing = sorted(supported - actual)
        raise SVMTrainingError(f"{name} harus mencakup seluruh tujuh kelas; kelas hilang: {missing}.")
    return np.ascontiguousarray(matrix, dtype=np.float32), np.ascontiguousarray(target, dtype=np.int64)


def _validate_feature_metadata(metadata: Mapping[str, Any] | None, feature_count: int) -> dict[str, Any]:
    if metadata is None:
        return {"feature_count": feature_count, "schema_sha256": None}
    if not isinstance(metadata, Mapping):
        raise SVMTrainingError("feature_metadata harus berupa mapping/dictionary.")
    try:
        normalized = json.loads(json.dumps(dict(metadata), sort_keys=True))
    except (TypeError, ValueError) as exc:
        raise SVMTrainingError(f"feature_metadata harus JSON-serializable: {exc}") from exc
    if normalized.get("feature_count") != feature_count:
        raise SVMTrainingError(
            "feature_metadata.feature_count tidak sama dengan jumlah kolom feature matrix."
        )
    fingerprint = normalized.get("schema_sha256")
    if fingerprint is not None and (
        not isinstance(fingerprint, str) or len(fingerprint) != 64
        or any(character not in "0123456789abcdef" for character in fingerprint.lower())
    ):
        raise SVMTrainingError("feature_metadata.schema_sha256 harus berupa SHA-256 hex 64 karakter.")
    return normalized


def _build_pipeline(kernel: str, c_value: float, config: SVMTrainingConfig) -> Pipeline:
    classifier = SVC(
        kernel=kernel,
        C=float(c_value),
        gamma=config.rbf_gamma if kernel == "rbf" else "scale",
        class_weight=config.class_weight,
        probability=False,
        decision_function_shape="ovr",
        random_state=config.random_state,
    )
    return Pipeline((
        ("scaler", StandardScaler()),
        ("classifier", classifier),
    ))


def _persist_bundle(
    pipeline: Pipeline,
    metadata: dict[str, Any],
    destination: Path,
) -> Path:
    destination = Path(destination).expanduser().resolve()
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=".tmp", prefix=f".{destination.stem}_",
            dir=destination.parent, delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        try:
            joblib.dump({
                "pipeline": pipeline,
                "metadata": metadata,
            }, temporary_path, compress=3)
            os.replace(temporary_path, destination)
        except Exception as exc:
            cleanup_error = None
            try:
                if temporary_path.exists():
                    temporary_path.unlink()
            except OSError as cleanup_exc:
                cleanup_error = cleanup_exc
            detail = f"; cleanup file sementara juga gagal: {cleanup_error}" if cleanup_error else ""
            raise SVMTrainingError(
                f"Gagal menyimpan model artifact '{destination}': {exc}{detail}"
            ) from exc
        return destination
    except SVMTrainingError:
        raise
    except OSError as exc:
        raise SVMTrainingError(f"Tidak dapat menyiapkan direktori model '{destination.parent}': {exc}") from exc


def train_and_select_model(
    X_train: Any,
    y_train: Any,
    X_valid: Any,
    y_valid: Any,
    *,
    config: SVMTrainingConfig = DEFAULT_SVM_CONFIG,
    feature_metadata: Mapping[str, Any] | None = None,
    artifact_path: str | Path | None = DEFAULT_MODEL_PATH,
) -> SVMTrainingResult:
    """Fit candidate SVM pipelines and select one using validation macro-F1.

    The validation set is used only for model selection. No test data is accepted
    by this API. StandardScaler is inside each sklearn Pipeline, so it is fitted
    only on X_train and reused unchanged for validation and future inference.
    """
    if not isinstance(config, SVMTrainingConfig):
        raise SVMTrainingError("config harus berupa SVMTrainingConfig.")
    train_x, train_y = _validate_matrix("train", X_train, y_train)
    valid_x, valid_y = _validate_matrix("valid", X_valid, y_valid)
    if train_x.shape[1] != valid_x.shape[1]:
        raise SVMTrainingError("Jumlah fitur train dan validation harus sama.")
    feature_info = _validate_feature_metadata(feature_metadata, train_x.shape[1])

    candidate_results: list[CandidateResult] = []
    fitted_candidates: list[tuple[tuple[float, float, float], str, float, Pipeline]] = []
    for kernel in config.kernels:
        for c_value in config.c_values:
            pipeline = _build_pipeline(kernel, float(c_value), config)
            try:
                pipeline.fit(train_x, train_y)
                predictions = pipeline.predict(valid_x)
            except (ValueError, TypeError, FloatingPointError) as exc:
                raise SVMTrainingError(
                    f"Training/evaluasi kandidat kernel={kernel}, C={c_value} gagal: {exc}"
                ) from exc
            accuracy = float(accuracy_score(valid_y, predictions))
            macro_f1 = float(f1_score(valid_y, predictions, labels=sorted(YOLO_CLASS_TO_NOMINAL),
                                      average="macro", zero_division=0))
            balanced_accuracy = float(balanced_accuracy_score(valid_y, predictions))
            candidate_results.append(CandidateResult(
                kernel=kernel, c_value=float(c_value),
                validation_accuracy=accuracy,
                validation_macro_f1=macro_f1,
                validation_balanced_accuracy=balanced_accuracy,
            ))
            # Macro-F1 is primary; accuracy and balanced accuracy break ties.
            fitted_candidates.append(((macro_f1, accuracy, balanced_accuracy), kernel,
                                      float(c_value), pipeline))

    _, best_kernel, best_c, best_pipeline = max(
        fitted_candidates,
        key=lambda item: (item[0], -config.kernels.index(item[1]), -config.c_values.index(item[2])),
    )
    best_candidate = next(
        item for item in candidate_results if item.kernel == best_kernel and item.c_value == best_c
    )
    saved_path: Path | None = None
    if artifact_path is not None:
        bundle_metadata = {
            "artifact_version": 1,
            "task": "rupiah_banknote_denomination_classification",
            "label_type": "yolo_class_id",
            "class_to_nominal": {str(key): value for key, value in YOLO_CLASS_TO_NOMINAL.items()},
            "feature_metadata": feature_info,
            "feature_count": int(train_x.shape[1]),
            "training_config": asdict(config),
            "selected_model": {
                "kernel": best_kernel,
                "C": best_c,
                "class_weight": config.class_weight,
                "probability": False,
            },
            "selection_metric": "validation_macro_f1",
            "validation_metrics": asdict(best_candidate),
            "candidate_metrics": [asdict(item) for item in candidate_results],
            "scikit_learn_version": sklearn.__version__,
            "scaler": "StandardScaler fitted on training data only",
        }
        saved_path = _persist_bundle(best_pipeline, bundle_metadata, Path(artifact_path))

    return SVMTrainingResult(
        best_pipeline=best_pipeline,
        best_kernel=best_kernel,
        best_c=best_c,
        validation_accuracy=best_candidate.validation_accuracy,
        validation_macro_f1=best_candidate.validation_macro_f1,
        validation_balanced_accuracy=best_candidate.validation_balanced_accuracy,
        candidates=tuple(candidate_results),
        artifact_path=saved_path,
    )


def load_trained_bundle(path: str | Path) -> dict[str, Any]:
    """Load a model bundle and validate its minimal artifact contract."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise SVMTrainingError(f"Model artifact tidak ditemukan: {source}")
    try:
        bundle = joblib.load(source)
    except Exception as exc:
        raise SVMTrainingError(f"Gagal membaca model artifact '{source}': {exc}") from exc
    if not isinstance(bundle, dict) or not isinstance(bundle.get("pipeline"), Pipeline):
        raise SVMTrainingError("Format model artifact tidak valid: pipeline tidak ditemukan.")
    if not isinstance(bundle.get("metadata"), dict):
        raise SVMTrainingError("Format model artifact tidak valid: metadata tidak ditemukan.")
    if "scaler" not in bundle["pipeline"].named_steps or "classifier" not in bundle["pipeline"].named_steps:
        raise SVMTrainingError("Pipeline artifact harus memuat scaler dan classifier.")
    expected_features = bundle["metadata"].get("feature_count")
    actual_features = getattr(bundle["pipeline"].named_steps["scaler"], "n_features_in_", None)
    if expected_features != actual_features:
        raise SVMTrainingError("Jumlah fitur pada metadata tidak cocok dengan pipeline model.")
    return bundle
