import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from src.evaluation.classification_evaluator import (
    ClassificationEvaluationError,
    evaluate_classifier,
)


def _dataset():
    X = np.arange(28, dtype=np.float32).reshape(14, 2)
    y = np.repeat(np.arange(7, dtype=np.int64), 2)
    return X, y


def test_evaluate_classifier_reports_metrics_and_persists_artifacts(tmp_path):
    X, y = _dataset()
    estimator = DummyClassifier(strategy="constant", constant=0)
    estimator.fit(X, y)

    result = evaluate_classifier(estimator, X, y, output_dir=tmp_path)

    assert result.support == 14
    assert result.accuracy == pytest.approx(2 / 14)
    assert result.macro_f1 >= 0.0
    assert len(result.confusion_matrix) == 7
    assert result.report_path.is_file()
    assert result.confusion_matrix_path.is_file()
    assert result.acceptance["all_targets_met"] is False


def test_evaluate_classifier_accepts_single_test_sample_per_class():
    X, y = _dataset()
    estimator = DummyClassifier(strategy="prior")
    estimator.fit(X, y)

    result = evaluate_classifier(estimator, X[::2], y[::2], output_dir=None)

    assert result.support == 7
    assert all(sum(row) == 1 for row in result.confusion_matrix)


def test_evaluate_classifier_rejects_non_finite_or_incomplete_test_data():
    X, y = _dataset()
    estimator = DummyClassifier(strategy="prior")
    estimator.fit(X, y)

    invalid_X = X.copy()
    invalid_X[0, 0] = np.nan
    with pytest.raises(ClassificationEvaluationError, match="finite"):
        evaluate_classifier(estimator, invalid_X, y, output_dir=None)

    with pytest.raises(ClassificationEvaluationError, match="tujuh kelas"):
        evaluate_classifier(estimator, X[:4], y[:4], output_dir=None)
