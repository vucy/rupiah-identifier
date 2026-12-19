"""Unit tests for leakage-safe SVM training and artifact persistence."""

import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.classification import (
    SVMTrainingError,
    load_trained_bundle,
    train_and_select_model,
)


def _make_dataset(samples_per_class: int = 4, seed: int = 17):
    rng = np.random.default_rng(seed)
    centers = np.arange(7, dtype=np.float32) * 4.0
    x_train = np.vstack([
        rng.normal(loc=center, scale=0.25, size=(samples_per_class, 6))
        for center in centers
    ]).astype(np.float32)
    y_train = np.repeat(np.arange(7, dtype=np.int64), samples_per_class)
    x_valid = np.vstack([
        rng.normal(loc=center, scale=0.25, size=(2, 6))
        for center in centers
    ]).astype(np.float32)
    y_valid = np.repeat(np.arange(7, dtype=np.int64), 2)
    return x_train, y_train, x_valid, y_valid


def test_training_selects_model_scales_train_only_and_persists_bundle(tmp_path):
    x_train, y_train, x_valid, y_valid = _make_dataset()
    artifact = tmp_path / "models" / "svm_pipeline.joblib"

    result = train_and_select_model(
        x_train, y_train, x_valid, y_valid, artifact_path=artifact,
    )

    assert result.best_kernel in {"rbf", "linear"}
    assert result.best_c > 0
    assert len(result.candidates) == 6
    assert isinstance(result.best_pipeline, Pipeline)
    assert isinstance(result.best_pipeline.named_steps["scaler"], StandardScaler)
    np.testing.assert_allclose(
        result.best_pipeline.named_steps["scaler"].mean_,
        x_train.mean(axis=0),
        rtol=1e-6,
        atol=1e-6,
    )
    assert result.artifact_path == artifact.resolve()
    bundle = load_trained_bundle(artifact)
    assert bundle["metadata"]["feature_count"] == x_train.shape[1]
    assert bundle["metadata"]["selection_metric"] == "validation_macro_f1"
    assert bundle["metadata"]["selected_model"]["probability"] is False
    np.testing.assert_array_equal(bundle["pipeline"].predict(x_valid), y_valid)


def test_training_accepts_minimum_one_sample_per_class_and_no_artifact():
    x_train, y_train, x_valid, y_valid = _make_dataset(samples_per_class=1)
    result = train_and_select_model(
        x_train, y_train, x_valid, y_valid, artifact_path=None,
    )

    assert result.artifact_path is None
    assert len(result.candidates) == 6
    assert result.validation_macro_f1 == pytest.approx(1.0)


def test_training_rejects_non_finite_features_and_missing_classes():
    x_train, y_train, x_valid, y_valid = _make_dataset()
    x_train[0, 0] = np.nan
    with pytest.raises(SVMTrainingError, match="finite"):
        train_and_select_model(x_train, y_train, x_valid, y_valid, artifact_path=None)

    x_train, y_train, x_valid, y_valid = _make_dataset()
    keep = y_valid != 6
    with pytest.raises(SVMTrainingError, match="seluruh tujuh kelas"):
        train_and_select_model(x_train, y_train, x_valid[keep], y_valid[keep], artifact_path=None)
