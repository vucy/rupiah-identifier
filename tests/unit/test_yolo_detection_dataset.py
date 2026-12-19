from pathlib import Path

import pytest

from src.dataset.yolo_detection_dataset import (
    YOLODatasetBuildError,
    build_class_agnostic_dataset,
)


def _source(root: Path) -> Path:
    for split in ("train", "valid"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        (root / split / "images" / "sample.jpg").write_bytes(b"image")
        (root / split / "labels" / "sample.txt").write_text(
            "2 0.5 0.5 0.4 0.3\n6 0.2 0.3 0.1 0.2\n", encoding="utf-8"
        )
    return root


def test_build_collapses_seven_class_annotations_without_touching_source(tmp_path):
    source = _source(tmp_path / "splits")
    output = build_class_agnostic_dataset(source, tmp_path / "detector")
    label = (output / "train" / "labels" / "sample.txt").read_text(encoding="utf-8")
    assert label.splitlines() == [
        "0 0.50000000 0.50000000 0.40000000 0.30000000",
        "0 0.20000000 0.30000000 0.10000000 0.20000000",
    ]
    assert (source / "train" / "labels" / "sample.txt").read_text().startswith("2 ")
    assert not (output / "test").exists()


def test_build_rejects_existing_output_without_overwrite(tmp_path):
    source = _source(tmp_path / "splits")
    output = tmp_path / "detector"
    output.mkdir()
    with pytest.raises(YOLODatasetBuildError, match="sudah ada"):
        build_class_agnostic_dataset(source, output)


def test_build_rejects_invalid_class_or_geometry_and_cleans_temp(tmp_path):
    source = _source(tmp_path / "splits")
    (source / "valid" / "labels" / "sample.txt").write_text(
        "7 0.5 0.5 0.4 0.3\n", encoding="utf-8"
    )
    output = tmp_path / "detector"
    with pytest.raises(YOLODatasetBuildError, match="class ID"):
        build_class_agnostic_dataset(source, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".detector.tmp-*"))
