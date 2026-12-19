from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "analyze_validation.py"
SPEC = importlib.util.spec_from_file_location("analyze_validation_under_test", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


class FakePipeline:
    def __init__(self, predictions: np.ndarray):
        self.predictions = predictions

    def predict(self, features: np.ndarray) -> np.ndarray:
        assert features.shape[0] == self.predictions.shape[0]
        return self.predictions.copy()


def _setup_analysis(monkeypatch, tmp_path: Path, labels: np.ndarray, predictions: np.ndarray):
    features = np.arange(labels.size * 2, dtype=np.float32).reshape(labels.size, 2)
    dataset = SimpleNamespace(
        features=features,
        labels=labels,
        image_count=labels.size,
        annotation_count=labels.size,
        skipped_annotation_count=0,
    )
    pipeline = FakePipeline(predictions)
    bundle = {"pipeline": pipeline, "metadata": {"feature_count": 2, "selected_model": {"kernel": "linear", "C": 0.1}}}
    monkeypatch.setattr(analysis, "load_trained_bundle", lambda path: bundle)
    monkeypatch.setattr(analysis, "build_feature_dataset", lambda root, progress=None: dataset)
    monkeypatch.setattr(
        analysis,
        "count_annotation_class_distribution",
        lambda root: {
            "image_count": 7,
            "annotation_count": 7,
            "per_class": {name: 1 for name in analysis.CLASS_NAMES},
        },
    )
    return tmp_path / "reports"


def test_run_validation_analysis_writes_validation_only_reports(monkeypatch, tmp_path):
    labels = np.repeat(np.arange(7, dtype=np.int64), 2)
    predictions = labels.copy()
    output_dir = _setup_analysis(monkeypatch, tmp_path, labels, predictions)

    result = analysis.run_validation_analysis(
        model_path=tmp_path / "frozen.joblib",
        train_root=tmp_path / "train",
        valid_root=tmp_path / "valid",
        output_dir=output_dir,
    )

    assert result["evaluation_split"] == "valid"
    assert result["metrics"]["accuracy"] == 1.0
    assert result["metrics"]["macro_f1"] == 1.0
    assert result["class_distribution"]["valid_feature_rois"]["roi_count"] == 14
    assert Path(result["report_path"]).is_file()
    assert Path(result["confusion_matrix_path"]).is_file()


def test_run_validation_analysis_accepts_one_sample_per_class(monkeypatch, tmp_path):
    labels = np.arange(7, dtype=np.int64)
    predictions = labels.copy()
    output_dir = _setup_analysis(monkeypatch, tmp_path, labels, predictions)

    result = analysis.run_validation_analysis(
        model_path=tmp_path / "frozen.joblib",
        train_root=tmp_path / "train",
        valid_root=tmp_path / "valid",
        output_dir=output_dir,
    )

    assert result["metrics"]["support"] == 7
    assert result["metrics"]["accuracy"] == 1.0
    assert len(result["per_class"]) == 7


def test_run_validation_analysis_rejects_feature_schema_mismatch(monkeypatch, tmp_path):
    labels = np.arange(7, dtype=np.int64)
    output_dir = _setup_analysis(monkeypatch, tmp_path, labels, labels)
    monkeypatch.setattr(
        analysis,
        "build_feature_dataset",
        lambda root, progress=None: SimpleNamespace(
            features=np.ones((7, 3), dtype=np.float32),
            labels=labels,
            image_count=7,
            annotation_count=7,
            skipped_annotation_count=0,
        ),
    )

    with pytest.raises(analysis.ValidationAnalysisError, match="tidak cocok dengan model"):
        analysis.run_validation_analysis(
            model_path=tmp_path / "frozen.joblib",
            train_root=tmp_path / "train",
            valid_root=tmp_path / "valid",
            output_dir=output_dir,
        )
