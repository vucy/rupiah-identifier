"""Unit tests for Stage 14 YOLO ground-truth feature dataset construction."""
from pathlib import Path

import numpy as np
import pytest

from src.pipeline.feature_dataset_builder import (
    FeatureDatasetError,
    _parse_label_line,
)


def test_parse_yolo_label_converts_normalized_box_to_pixel_bounds():
    result = _parse_label_line("0 0.5 0.5 0.5 0.5", 1, 200, 100)
    assert result == (0, 50, 25, 150, 75)


def test_parse_yolo_label_accepts_boundary_box_clipped_to_image():
    result = _parse_label_line("6 0.0 0.0 0.4 0.4", 1, 100, 100)
    assert result == (6, 0, 0, 20, 20)


def test_parse_yolo_label_rejects_invalid_class_and_geometry():
    with pytest.raises(FeatureDatasetError):
        _parse_label_line("7 0.5 0.5 0.2 0.2", 1, 100, 100)
    with pytest.raises(FeatureDatasetError):
        _parse_label_line("1 0.5 0.5 0 0.2", 1, 100, 100)


def test_build_feature_dataset_extracts_all_annotated_classes(tmp_path, monkeypatch):
    from src.pipeline import feature_dataset_builder as builder

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "sample.jpg").write_bytes(b"fake-image")
    lines = [
        f"{class_id} 0.5 0.5 0.4 0.4"
        for class_id in range(7)
    ]
    (labels / "sample.txt").write_text("\n".join(lines), encoding="utf-8")
    monkeypatch.setattr(
        builder, "load_image",
        lambda _path: np.full((100, 100, 3), 120, dtype=np.uint8),
    )
    monkeypatch.setattr(
        builder, "extract_features",
        lambda _roi: np.zeros((3830,), dtype=np.float32),
    )
    result = builder.build_feature_dataset(tmp_path)
    assert result.features.shape == (7, 3830)
    assert result.labels.tolist() == list(range(7))
    assert result.image_count == 1
    assert result.annotation_count == 7


def test_build_feature_dataset_rejects_missing_split_folders(tmp_path):
    from src.pipeline.feature_dataset_builder import build_feature_dataset

    with pytest.raises(FeatureDatasetError, match="images"):
        build_feature_dataset(tmp_path)


def test_parse_yolo_label_skips_roi_below_minimum_dimension():
    # A 15-pixel-wide crop is below the feature dataset minimum of 16 pixels.
    assert _parse_label_line("2 0.0117043781 0.0936967921 0.0234087563 0.0780185842", 4, 640, 640) is None


def test_parse_yolo_label_accepts_exact_minimum_dimension():
    result = _parse_label_line("2 0.5 0.5 0.025 0.025", 1, 640, 640)
    assert result == (2, 312, 312, 328, 328)


def test_build_feature_dataset_skips_tiny_annotation_and_reports_count(tmp_path, monkeypatch):
    from src.pipeline import feature_dataset_builder as builder

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "sample.jpg").write_bytes(b"fake-image")
    lines = [f"{class_id} 0.5 0.5 0.4 0.4" for class_id in range(7)]
    lines.append("2 0.0117043781 0.0936967921 0.0234087563 0.0780185842")
    (labels / "sample.txt").write_text("\n".join(lines), encoding="utf-8")
    monkeypatch.setattr(
        builder, "load_image",
        lambda _path: np.full((640, 640, 3), 120, dtype=np.uint8),
    )
    monkeypatch.setattr(
        builder, "extract_features",
        lambda _roi: np.zeros((3830,), dtype=np.float32),
    )

    result = builder.build_feature_dataset(tmp_path)

    assert result.features.shape == (7, 3830)
    assert result.labels.tolist() == list(range(7))
    assert result.annotation_count == 7
    assert result.skipped_annotation_count == 1
