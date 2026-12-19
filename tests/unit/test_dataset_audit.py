from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.audit_datasets import audit_archive, _parse_yolo_label


def _png_bytes() -> bytes:
    image = np.full((32, 48, 3), 127, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_audit_archive_reads_class_folder_and_counts_duplicates(tmp_path: Path) -> None:
    archive = tmp_path / "classification.zip"
    image = _png_bytes()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("dataset/Rp10k/a.png", image)
        zf.writestr("dataset/Rp10k/copy.png", image)
        zf.writestr("dataset/Rp5k/b.png", _png_bytes())

    records, summary = audit_archive(archive)

    assert len(records) == 3
    assert summary["readable_images"] == 3
    assert summary["class_image_counts"] == {"Rp10k": 2, "Rp5k": 1}
    assert len(summary["duplicate_sha256_groups"]) == 1


def test_parse_yolo_label_accepts_boundary_box_and_rejects_outside_box() -> None:
    raw = (
        "0 0.5 0.5 1.0 1.0\n"
        "1 0.3 0.5 0.4 0.4\n"
        "2 0.9 0.5 0.4 0.4\n"
    ).encode()

    valid, invalid, errors = _parse_yolo_label(raw)

    assert valid == 2
    assert invalid == 1
    assert "extends outside image" in errors[0]


def test_audit_archive_rejects_missing_or_invalid_zip(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        audit_archive(tmp_path / "missing.zip")

    invalid_zip = tmp_path / "broken.zip"
    invalid_zip.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="Gagal membaca ZIP"):
        audit_archive(invalid_zip)
