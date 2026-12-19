"""Build leakage-safe feature matrices from YOLO ground-truth annotations."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from config.class_labels import YOLO_CLASS_TO_NOMINAL
from src.features.feature_extractor import extract_features
from src.input.image_loader import load_image
from src.roi.roi_extractor import ROIResult
from src.preprocessing.image_preprocessor import preprocess_image


class FeatureDatasetError(ValueError):
    """Raised when split images and YOLO labels cannot form valid feature data."""


@dataclass(frozen=True, slots=True)
class FeatureDataset:
    features: np.ndarray
    labels: np.ndarray
    image_count: int
    annotation_count: int
    skipped_annotation_count: int = 0


def _normalized_roi(crop: np.ndarray, index: int) -> ROIResult:
    height, width = crop.shape[:2]
    mask = np.full((height, width), 255, dtype=np.uint8)
    target_width, target_height = 256, 128
    scale = min(target_width / width, target_height / height)
    resized_width = max(1, min(target_width, int(round(width * scale))))
    resized_height = max(1, min(target_height, int(round(height * scale))))
    resized_image = cv2.resize(
        crop, (resized_width, resized_height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    resized_mask = cv2.resize(mask, (resized_width, resized_height), interpolation=cv2.INTER_NEAREST)
    normalized_image = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    normalized_mask = np.zeros((target_height, target_width), dtype=np.uint8)
    x_offset = (target_width - resized_width) // 2
    y_offset = (target_height - resized_height) // 2
    normalized_image[y_offset:y_offset + resized_height, x_offset:x_offset + resized_width] = resized_image
    normalized_mask[y_offset:y_offset + resized_height, x_offset:x_offset + resized_width] = resized_mask
    return ROIResult(
        index=index, x=0, y=0, width=width, height=height,
        image_bgr=np.ascontiguousarray(crop.copy()),
        mask=mask,
        normalized_image_bgr=normalized_image,
        normalized_mask=normalized_mask,
    )


def _parse_label_line(
    line: str, line_number: int, image_width: int, image_height: int
) -> tuple[int, int, int, int, int] | None:
    parts = line.split()
    if len(parts) != 5:
        raise FeatureDatasetError(f"Format label baris {line_number} harus memiliki 5 kolom.")
    try:
        class_float, cx, cy, box_w, box_h = (float(value) for value in parts)
    except ValueError as exc:
        raise FeatureDatasetError(f"Label baris {line_number} bukan angka valid.") from exc
    if not all(np.isfinite(value) for value in (class_float, cx, cy, box_w, box_h)):
        raise FeatureDatasetError(f"Label baris {line_number} mengandung nilai non-finite.")
    if not class_float.is_integer() or int(class_float) not in YOLO_CLASS_TO_NOMINAL:
        raise FeatureDatasetError(f"Class ID pada baris {line_number} tidak didukung.")
    if not (0 < box_w <= 1 and 0 < box_h <= 1 and 0 <= cx <= 1 and 0 <= cy <= 1):
        raise FeatureDatasetError(f"Koordinat YOLO baris {line_number} di luar rentang 0..1.")
    x1 = max(0, int(round((cx - box_w / 2) * image_width)))
    y1 = max(0, int(round((cy - box_h / 2) * image_height)))
    x2 = min(image_width, int(round((cx + box_w / 2) * image_width)))
    y2 = min(image_height, int(round((cy + box_h / 2) * image_height)))
    # A valid YOLO annotation can still describe a crop too small to provide
    # reliable visual features. Return None so the dataset builder can skip it
    # explicitly and report the count instead of aborting the entire split.
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    return int(class_float), x1, y1, x2, y2


def build_feature_dataset(
    split_root: str | Path,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> FeatureDataset:
    """Extract one ground-truth crop per YOLO annotation in a split folder.

    Expected layout: <split_root>/images and <split_root>/labels. This builder
    uses annotations only to create labeled training ROIs, never for inference.
    """
    root = Path(split_root).expanduser()
    images_dir, labels_dir = root / "images", root / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FeatureDatasetError(
            f"Split harus memiliki folder images/ dan labels/: {root}"
        )
    image_paths = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )
    if not image_paths:
        raise FeatureDatasetError(f"Tidak ada gambar pada split: {images_dir}")
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    skipped_annotation_count = 0
    for image_index, image_path in enumerate(image_paths, start=1):
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FeatureDatasetError(f"Label tidak ditemukan untuk {image_path.name}: {label_path}")
        try:
            raw_image = load_image(image_path)
            image = preprocess_image(raw_image).image_bgr
            raw_lines = label_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError, ValueError) as exc:
            raise FeatureDatasetError(f"Gagal membaca pasangan {image_path.name}: {exc}") from exc
        if not raw_lines:
            raise FeatureDatasetError(f"Label kosong untuk gambar: {image_path.name}")
        height, width = image.shape[:2]
        for line_number, line in enumerate(raw_lines, start=1):
            if not line.strip():
                continue
            parsed = _parse_label_line(line, line_number, width, height)
            if parsed is None:
                skipped_annotation_count += 1
                continue
            class_id, x1, y1, x2, y2 = parsed
            roi = _normalized_roi(image[y1:y2, x1:x2], len(vectors) + 1)
            vectors.append(extract_features(roi))
            labels.append(class_id)
        if progress is not None:
            progress(image_index, len(image_paths))
    if not vectors:
        raise FeatureDatasetError(f"Tidak ada anotasi valid pada split: {root}")
    feature_matrix = np.vstack(vectors).astype(np.float32, copy=False)
    label_vector = np.asarray(labels, dtype=np.int64)
    present = set(int(value) for value in np.unique(label_vector))
    missing = sorted(set(YOLO_CLASS_TO_NOMINAL) - present)
    if missing:
        raise FeatureDatasetError(f"Split tidak mencakup tujuh kelas; kelas hilang: {missing}.")
    return FeatureDataset(
        feature_matrix, label_vector, len(image_paths), len(labels),
        skipped_annotation_count,
    )
