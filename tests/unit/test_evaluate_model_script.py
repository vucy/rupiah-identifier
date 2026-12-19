from pathlib import Path

import numpy as np
import pytest

from src.evaluation.classification_evaluator import (
    ClassificationEvaluationResult,
)
from src.pipeline.feature_dataset_builder import FeatureDataset
import scripts.evaluate_model as evaluation_script


def _feature_dataset(sample_count=7):
    labels = np.arange(7, dtype=np.int64)
    features = np.arange(sample_count * 3, dtype=np.float32).reshape(sample_count, 3)
    return FeatureDataset(
        features=features,
        labels=labels,
        image_count=sample_count,
        annotation_count=sample_count,
        skipped_annotation_count=0,
    )


def _evaluation_result():
    return ClassificationEvaluationResult(
        accuracy=1.0,
        macro_precision=1.0,
        macro_recall=1.0,
        macro_f1=1.0,
        weighted_f1=1.0,
        balanced_accuracy=1.0,
        support=7,
        per_class={},
        confusion_matrix=tuple(tuple(1 if i == j else 0 for j in range(7)) for i in range(7)),
        acceptance={
            "accuracy_target_met": True,
            "macro_f1_target_met": True,
            "all_targets_met": True,
        },
        report_path=Path("report.json"),
        confusion_matrix_path=Path("confusion.csv"),
    )


def test_run_test_evaluation_uses_frozen_pipeline_and_test_split(monkeypatch, tmp_path):
    dataset = _feature_dataset()
    calls = {}

    monkeypatch.setattr(
        evaluation_script,
        "load_trained_bundle",
        lambda path: {
            "pipeline": object(),
            "metadata": {"feature_count": 3},
        },
    )
    monkeypatch.setattr(
        evaluation_script,
        "build_feature_dataset",
        lambda root, progress=None: dataset,
    )

    def fake_evaluate(estimator, features, labels, **kwargs):
        calls["estimator"] = estimator
        calls["features"] = features
        calls["labels"] = labels
        calls["kwargs"] = kwargs
        return _evaluation_result()

    monkeypatch.setattr(evaluation_script, "evaluate_classifier", fake_evaluate)

    returned_dataset, result = evaluation_script.run_test_evaluation(
        test_root=tmp_path / "test",
        model_path=tmp_path / "model.joblib",
        output_dir=tmp_path / "reports",
    )

    assert returned_dataset is dataset
    assert result.accuracy == 1.0
    assert calls["features"].shape == (7, 3)
    assert calls["kwargs"]["accuracy_target"] == 0.90
    assert calls["kwargs"]["macro_f1_target"] == 0.90


def test_run_test_evaluation_accepts_minimum_one_sample_per_class(monkeypatch):
    dataset = _feature_dataset(sample_count=7)
    monkeypatch.setattr(
        evaluation_script,
        "load_trained_bundle",
        lambda path: {"pipeline": object(), "metadata": {"feature_count": 3}},
    )
    monkeypatch.setattr(
        evaluation_script, "build_feature_dataset", lambda root, progress=None: dataset
    )
    monkeypatch.setattr(
        evaluation_script, "evaluate_classifier", lambda *args, **kwargs: _evaluation_result()
    )

    returned_dataset, _ = evaluation_script.run_test_evaluation()

    assert returned_dataset.annotation_count == 7


def test_run_test_evaluation_rejects_feature_schema_mismatch(monkeypatch):
    dataset = _feature_dataset()
    monkeypatch.setattr(
        evaluation_script,
        "load_trained_bundle",
        lambda path: {"pipeline": object(), "metadata": {"feature_count": 4}},
    )
    monkeypatch.setattr(
        evaluation_script, "build_feature_dataset", lambda root, progress=None: dataset
    )

    with pytest.raises(RuntimeError, match="Skema fitur test tidak cocok"):
        evaluation_script.run_test_evaluation()
