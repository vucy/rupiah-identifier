"""Tests for deterministic training-only undersampling of CNN ROI labels."""
import numpy as np
import pytest

from src.pipeline.cnn_dataset_builder import (
    CNNDatasetError,
    select_undersampled_indices,
)


def test_undersampling_caps_only_dominant_classes_deterministically():
    labels = np.asarray(
        [0] * 3 + [1] * 4 + [2] * 12 + [3] * 10 + [4] * 6 + [5] * 2 + [6] * 5,
        dtype=np.int64,
    )

    first = select_undersampled_indices(labels, dominant_class_ids=(2, 3), seed=42)
    second = select_undersampled_indices(labels, dominant_class_ids=(2, 3), seed=42)
    selected = labels[np.asarray(first)]

    assert first == second
    assert len(first) == 3 + 4 + 6 + 6 + 6 + 2 + 5
    assert np.sum(selected == 2) == 6
    assert np.sum(selected == 3) == 6
    assert np.sum(selected == 0) == 3
    assert np.sum(selected == 5) == 2


def test_undersampling_keeps_all_samples_when_dominant_classes_are_not_larger():
    labels = np.repeat(np.arange(7, dtype=np.int64), 3)

    indices = select_undersampled_indices(labels, dominant_class_ids=(2, 3), seed=9)

    assert indices == tuple(range(labels.size))


def test_undersampling_rejects_missing_class_or_invalid_seed():
    labels = np.repeat(np.arange(6, dtype=np.int64), 2)

    with pytest.raises(CNNDatasetError, match="tujuh kelas"):
        select_undersampled_indices(labels)

    complete = np.repeat(np.arange(7, dtype=np.int64), 2)
    with pytest.raises(CNNDatasetError, match="seed"):
        select_undersampled_indices(complete, seed=-1)


def _write_seven_class_split(root):
    import cv2

    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    image = np.full((128, 128, 3), 140, dtype=np.uint8)
    cv2.imwrite(str(images / "sample.jpg"), image)
    rows = [f"{class_id} 0.5 0.5 0.4 0.4" for class_id in range(7)]
    (labels / "sample.txt").write_text("\n".join(rows), encoding="utf-8")
    return images, labels


def test_build_cnn_dataset_reads_ground_truth_roi_and_returns_tensor(tmp_path):
    from src.pipeline.cnn_dataset_builder import build_cnn_dataset

    _write_seven_class_split(tmp_path)
    result = build_cnn_dataset(tmp_path, training=False)
    tensor, class_id = result.dataset[0]

    assert result.samples_before_sampling == 7
    assert result.samples_after_sampling == 7
    assert tensor.shape == (3, 224, 224)
    assert class_id == 0
    assert result.class_counts_after == {class_id: 1 for class_id in range(7)}


def test_build_cnn_dataset_skips_tiny_roi_without_changing_validation_distribution(tmp_path):
    from src.pipeline.cnn_dataset_builder import build_cnn_dataset

    _write_seven_class_split(tmp_path)
    label_path = tmp_path / "labels" / "sample.txt"
    label_path.write_text(
        label_path.read_text(encoding="utf-8") + "\n2 0.01 0.01 0.01 0.01",
        encoding="utf-8",
    )

    result = build_cnn_dataset(tmp_path, training=False, undersample_dominant=False)

    assert result.skipped_small_boxes == 1
    assert result.samples_after_sampling == 7
    assert result.class_counts_after[2] == 1


def test_build_cnn_dataset_rejects_undersampling_on_validation_split(tmp_path):
    from src.pipeline.cnn_dataset_builder import build_cnn_dataset

    with pytest.raises(CNNDatasetError, match="hanya boleh diterapkan"):
        build_cnn_dataset(tmp_path, training=False, undersample_dominant=True)
