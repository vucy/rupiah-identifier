from pathlib import Path

import pytest

from src.dataset_preparation import (
    DatasetPreparationError,
    ImageRecord,
    SourceGroup,
    build_source_groups,
    _labels_equivalent,
    source_key_from_path,
    stratified_group_split,
)


def make_record(name: str, classes: set[int], source_key: str | None = None) -> ImageRecord:
    path = Path(name)
    return ImageRecord(
        source_path=path,
        label_path=path.with_suffix(".txt"),
        relative_path=name,
        source_key=source_key or source_key_from_path(name),
        sha256=f"hash-{name}",
        classes=frozenset(classes),
        normalized_label="",
    )


def test_happy_path_groups_variants_and_splits_all_classes() -> None:
    records = []
    for class_id in range(7):
        for source_index in range(8):
            source = f"source-{class_id}-{source_index}"
            for variant in range(3):
                filename = f"{source}_jpg.rf.{variant:032x}.jpg"
                records.append(make_record(f"train/images/{filename}", {class_id}))
    groups = build_source_groups(records)
    result = stratified_group_split(groups, seed=42, restarts=8)

    assert set(result) == {"train", "valid", "test"}
    assert sum(len(group.records) for split in result.values() for group in split) == 168
    assigned = {group.source_key: split for split, values in result.items() for group in values}
    assert len(assigned) == len(groups)
    for split_groups in result.values():
        present = set().union(*(record.classes for group in split_groups for record in group.records))
        assert present == set(range(7))


def test_boundary_singleton_groups_are_not_split_or_duplicated() -> None:
    groups = [
        SourceGroup(f"g-{class_id}-{i}", [make_record(f"{class_id}-{i}.jpg", {class_id})],
                    [int(class_index == class_id) for class_index in range(7)])
        for class_id in range(7) for i in range(3)
    ]
    result = stratified_group_split(groups, seed=7, restarts=4)
    flattened = [group for values in result.values() for group in values]
    assert len(flattened) == len(groups)
    assert len({group.source_key for group in flattened}) == len(groups)


def test_invalid_input_missing_class_fails_closed() -> None:
    groups = [
        SourceGroup("only-rp1000", [make_record("one.jpg", {0})], [1, 0, 0, 0, 0, 0, 0]),
        SourceGroup("only-rp2000", [make_record("two.jpg", {3})], [0, 0, 0, 1, 0, 0, 0]),
    ]
    with pytest.raises(DatasetPreparationError, match="Dataset tidak memuat kelas"):
        stratified_group_split(groups)


def test_duplicate_labels_accept_tiny_coordinate_drift() -> None:
    label_a = "3 0.3625 0.66484375 0.56171875 0.33359375"
    label_b = "3 0.3625 0.66484375 0.5625 0.334375"
    assert _labels_equivalent(label_a, label_b, tolerance=0.001)


def test_duplicate_labels_accept_tolerance_boundary_and_reordered_boxes() -> None:
    label_a = "3 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1"
    label_b = "1 0.2 0.2 0.1 0.1\n3 0.501 0.5 0.2 0.2"
    assert _labels_equivalent(label_a, label_b, tolerance=0.001)


def test_duplicate_labels_reject_class_or_coordinate_conflict() -> None:
    label_a = "3 0.5 0.5 0.2 0.2"
    different_class = "4 0.5 0.5 0.2 0.2"
    different_box = "3 0.503 0.5 0.2 0.2"
    assert not _labels_equivalent(label_a, different_class, tolerance=0.001)
    assert not _labels_equivalent(label_a, different_box, tolerance=0.001)
