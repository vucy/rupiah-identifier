"""Unit tests for validation-calibrated rejection and prediction handling."""

import json

import numpy as np
import pytest

from src.classification import (
    PredictionCalibration,
    PredictionValidationError,
    calibrate_rejection_threshold,
    load_calibration,
    load_trained_bundle,
    predict_validated,
    train_and_select_model,
)


def _dataset():
    rng = np.random.default_rng(2026)
    centers = np.arange(7, dtype=np.float32) * 5.0
    x_train = np.vstack([rng.normal(center, 0.15, (5, 6)) for center in centers]).astype(np.float32)
    y_train = np.repeat(np.arange(7, dtype=np.int64), 5)
    x_valid = np.vstack([rng.normal(center, 0.15, (3, 6)) for center in centers]).astype(np.float32)
    y_valid = np.repeat(np.arange(7, dtype=np.int64), 3)
    return x_train, y_train, x_valid, y_valid


def test_calibration_persists_and_predictions_map_to_valid_nominals(tmp_path):
    x_train, y_train, x_valid, y_valid = _dataset()
    model_path = tmp_path / "model.joblib"
    calibration_path = tmp_path / "calibration.json"
    train_and_select_model(x_train, y_train, x_valid, y_valid, artifact_path=model_path)

    calibration = calibrate_rejection_threshold(
        model_path, x_valid, y_valid, output_path=calibration_path,
    )
    loaded = load_calibration(calibration_path, model_path)
    bundle = load_trained_bundle(model_path)
    predictions = predict_validated(bundle["pipeline"], x_valid, loaded)

    assert calibration.sample_count == len(y_valid)
    assert loaded.model_fingerprint == calibration.model_fingerprint
    assert len(predictions) == len(y_valid)
    assert all(item.recognized and item.class_id in range(7) for item in predictions)
    assert all(item.nominal in {1000, 2000, 5000, 10000, 20000, 50000, 100000} for item in predictions)
    assert json.loads(calibration_path.read_text(encoding="utf-8"))["sample_count"] == len(y_valid)


def test_prediction_threshold_boundary_is_inclusive_and_low_score_is_unknown():
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    x_train, y_train, x_valid, y_valid = _dataset()
    result = train_and_select_model(x_train, y_train, x_valid, y_valid, artifact_path=None)
    pipeline = result.best_pipeline
    scores = pipeline.decision_function(x_valid[:1])
    threshold = float(np.max(scores))
    calibration = PredictionCalibration(threshold, 1.0, 1.0, 1, "a" * 64)
    at_boundary = predict_validated(pipeline, x_valid[:1], calibration)
    assert at_boundary[0].recognized

    rejecting = PredictionCalibration(float(np.max(scores)) + 1.0, 1.0, 1.0, 1, "a" * 64)
    unknown = predict_validated(pipeline, x_valid[:1], rejecting)
    assert not unknown[0].recognized
    assert unknown[0].class_id is None and unknown[0].nominal is None


def test_calibration_rejects_invalid_features_and_incomplete_validation_classes(tmp_path):
    x_train, y_train, x_valid, y_valid = _dataset()
    model_path = tmp_path / "model.joblib"
    train_and_select_model(x_train, y_train, x_valid, y_valid, artifact_path=model_path)

    invalid = x_valid.copy()
    invalid[0, 0] = np.nan
    with pytest.raises(PredictionValidationError, match="finite"):
        calibrate_rejection_threshold(model_path, invalid, y_valid)

    keep = y_valid != 6
    with pytest.raises(PredictionValidationError, match="seluruh tujuh kelas"):
        calibrate_rejection_threshold(model_path, x_valid[keep], y_valid[keep])

    with pytest.raises(PredictionValidationError):
        load_calibration(tmp_path / "missing.json", model_path)
