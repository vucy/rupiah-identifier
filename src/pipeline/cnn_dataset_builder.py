"""Build ResNet18 ROI datasets from YOLO-annotated image splits."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any, Callable

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, Subset
from torchvision import transforms

from config.class_labels import YOLO_CLASS_TO_NOMINAL
from config.settings import SUPPORTED_IMAGE_EXTENSIONS
from src.input.image_loader import load_image
from src.preprocessing.image_preprocessor import preprocess_image


class CNNDatasetError(ValueError):
    """Raised when a YOLO split cannot be converted into valid CNN ROIs."""


@dataclass(frozen=True, slots=True)
class ROISample:
    image_path: Path
    box: tuple[int, int, int, int]
    class_id: int


@dataclass(frozen=True, slots=True)
class CNNDatasetBuildResult:
    dataset: Dataset
    samples_before_sampling: int
    samples_after_sampling: int
    class_counts_before: dict[int, int]
    class_counts_after: dict[int, int]
    skipped_small_boxes: int


class LetterboxResize:
    """Resize without changing ROI aspect ratio, then pad to a square."""

    def __init__(self, size: int = 224, fill: tuple[int, int, int] = (0, 0, 0)) -> None:
        if isinstance(size, bool) or not isinstance(size, int) or size < 32:
            raise CNNDatasetError("Ukuran input CNN minimal 32 piksel.")
        self.size = size
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        if not isinstance(image, Image.Image):
            raise CNNDatasetError("Transform ROI harus menerima PIL.Image.")
        try:
            return ImageOps.pad(
                image.convert("RGB"),
                (self.size, self.size),
                method=Image.Resampling.BILINEAR,
                color=self.fill,
                centering=(0.5, 0.5),
            )
        except (ValueError, OSError) as exc:
            raise CNNDatasetError(f"Gagal melakukan letterbox ROI: {exc}") from exc


def build_roi_transform(*, training: bool, input_size: int = 224):
    """Create train-only augmentation and ImageNet normalization."""
    operations: list[Callable] = [LetterboxResize(input_size)]
    if training:
        # No horizontal flip or random crop: banknote text/design must remain intact.
        operations.extend((
            transforms.RandomRotation(degrees=7, fill=(0, 0, 0)),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.015),
        ))
    operations.extend((
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ))
    return transforms.Compose(operations)


def _parse_yolo_box(
    line: str, line_number: int, width: int, height: int
) -> tuple[int, int, int, int, int] | None:
    parts = line.split()
    if len(parts) != 5:
        raise CNNDatasetError(f"Label baris {line_number} harus memiliki 5 kolom YOLO.")
    try:
        class_value, cx, cy, box_w, box_h = (float(value) for value in parts)
    except ValueError as exc:
        raise CNNDatasetError(f"Label baris {line_number} bukan angka valid.") from exc
    values = (class_value, cx, cy, box_w, box_h)
    if not all(np.isfinite(value) for value in values):
        raise CNNDatasetError(f"Label baris {line_number} mengandung nilai non-finite.")
    if not class_value.is_integer() or int(class_value) not in YOLO_CLASS_TO_NOMINAL:
        raise CNNDatasetError(f"Class ID pada label baris {line_number} tidak didukung.")
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < box_w <= 1.0 and 0.0 < box_h <= 1.0):
        raise CNNDatasetError(f"Koordinat YOLO pada baris {line_number} di luar rentang 0..1.")
    x1 = max(0, int(round((cx - box_w / 2) * width)))
    y1 = max(0, int(round((cy - box_h / 2) * height)))
    x2 = min(width, int(round((cx + box_w / 2) * width)))
    y2 = min(height, int(round((cy + box_h / 2) * height)))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    return int(class_value), x1, y1, x2, y2


def select_undersampled_indices(
    labels: Any,
    *,
    dominant_class_ids: tuple[int, ...] = (2, 3),
    seed: int = 42,
) -> tuple[int, ...]:
    """Deterministically cap dominant classes to the largest non-dominant class.

    The operation returns indices only; it never modifies or deletes source data.
    It is intended for the training split only. Validation/test must not call it.
    """
    target = np.asarray(labels)
    supported = set(YOLO_CLASS_TO_NOMINAL)
    if target.ndim != 1 or target.size == 0 or target.dtype.kind not in "iu":
        raise CNNDatasetError("labels harus berupa array integer 1D yang tidak kosong.")
    actual = set(int(value) for value in np.unique(target))
    if not actual.issubset(supported):
        raise CNNDatasetError(f"Label memuat class ID tidak didukung: {sorted(actual - supported)}.")
    if actual != supported:
        raise CNNDatasetError(f"Label harus mencakup tujuh kelas; kelas hilang: {sorted(supported - actual)}.")
    if (not isinstance(dominant_class_ids, tuple)
            or any(isinstance(value, bool) or not isinstance(value, int) or value not in supported
                   for value in dominant_class_ids)
            or len(set(dominant_class_ids)) != len(dominant_class_ids)):
        raise CNNDatasetError("dominant_class_ids harus tuple class ID valid tanpa duplikasi.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise CNNDatasetError("seed harus integer non-negatif.")

    counts = Counter(int(value) for value in target)
    reference_counts = [count for class_id, count in counts.items()
                        if class_id not in dominant_class_ids]
    if not reference_counts:
        raise CNNDatasetError("Tidak ada kelas referensi untuk menentukan batas undersampling.")
    cap = max(reference_counts)
    rng = random.Random(seed)
    selected: set[int] = set()
    for class_id in sorted(supported):
        indices = [index for index, value in enumerate(target) if int(value) == class_id]
        if class_id in dominant_class_ids and len(indices) > cap:
            indices = sorted(rng.sample(indices, cap))
        selected.update(indices)
    return tuple(sorted(selected))


class BanknoteROIDataset(Dataset):
    """Lazy image ROI dataset; each item is one ground-truth YOLO box."""

    def __init__(
        self,
        samples: list[ROISample],
        *,
        training: bool,
        input_size: int = 224,
    ) -> None:
        if not samples:
            raise CNNDatasetError("Dataset ROI tidak boleh kosong.")
        self.samples = tuple(samples)
        self.input_size = input_size
        self.transform = build_roi_transform(training=training, input_size=input_size)
        self._cached_path: Path | None = None
        self._cached_image: np.ndarray | None = None

    @property
    def labels(self) -> np.ndarray:
        return np.asarray([sample.class_id for sample in self.samples], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.samples)

    def _read_preprocessed(self, path: Path) -> np.ndarray:
        if path == self._cached_path and self._cached_image is not None:
            return self._cached_image
        try:
            image = preprocess_image(load_image(path)).image_bgr
        except Exception as exc:
            raise CNNDatasetError(f"Gagal memuat/preprocess gambar '{path}': {exc}") from exc
        self._cached_path = path
        self._cached_image = image
        return image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(self.samples):
            raise IndexError(f"Index dataset di luar batas: {index}")
        sample = self.samples[index]
        try:
            image = self._read_preprocessed(sample.image_path)
            x1, y1, x2, y2 = sample.box
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                raise CNNDatasetError(f"ROI kosong pada {sample.image_path}.")
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)
            tensor = self.transform(pil_image)
        except CNNDatasetError:
            raise
        except Exception as exc:
            raise CNNDatasetError(
                f"Gagal membentuk tensor ROI '{sample.image_path}' (index {index}): {exc}"
            ) from exc
        if not isinstance(tensor, torch.Tensor) or tensor.shape != (3, self.input_size, self.input_size):
            raise CNNDatasetError("Transform menghasilkan tensor ROI dengan bentuk tidak valid.")
        return tensor, sample.class_id


def build_cnn_dataset(
    split_root: str | Path,
    *,
    training: bool,
    undersample_dominant: bool = False,
    dominant_class_ids: tuple[int, ...] = (2, 3),
    seed: int = 42,
    input_size: int = 224,
) -> CNNDatasetBuildResult:
    """Build a CNN ROI dataset from <split>/images and <split>/labels.

    Undersampling is opt-in and should only be enabled for the training split.
    """
    if not isinstance(training, bool) or not isinstance(undersample_dominant, bool):
        raise CNNDatasetError("training dan undersample_dominant harus boolean.")
    if undersample_dominant and not training:
        raise CNNDatasetError("Undersampling hanya boleh diterapkan pada split training.")
    root = Path(split_root).expanduser().resolve()
    images_dir, labels_dir = root / "images", root / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise CNNDatasetError(f"Split harus memiliki folder images/ dan labels/: {root}")
    image_paths = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise CNNDatasetError(f"Tidak ada gambar pada split: {images_dir}")

    samples: list[ROISample] = []
    skipped_small = 0
    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise CNNDatasetError(f"Label pasangan tidak ditemukan: {label_path}")
        try:
            image = preprocess_image(load_image(image_path)).image_bgr
            raw_lines = label_path.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeError, ValueError) as exc:
            raise CNNDatasetError(f"Gagal membaca pasangan '{image_path.name}': {exc}") from exc
        if not raw_lines:
            raise CNNDatasetError(f"Label kosong untuk gambar: {image_path.name}")
        height, width = image.shape[:2]
        for line_number, line in enumerate(raw_lines, start=1):
            if not line.strip():
                continue
            parsed = _parse_yolo_box(line, line_number, width, height)
            if parsed is None:
                skipped_small += 1
                continue
            class_id, x1, y1, x2, y2 = parsed
            samples.append(ROISample(image_path, (x1, y1, x2, y2), class_id))

    if not samples:
        raise CNNDatasetError(f"Tidak ada ROI valid pada split: {root}")
    labels = np.asarray([sample.class_id for sample in samples], dtype=np.int64)
    counts_before = {class_id: int(np.sum(labels == class_id)) for class_id in sorted(YOLO_CLASS_TO_NOMINAL)}
    if set(np.unique(labels).tolist()) != set(YOLO_CLASS_TO_NOMINAL):
        missing = sorted(set(YOLO_CLASS_TO_NOMINAL) - set(np.unique(labels).tolist()))
        raise CNNDatasetError(f"Split tidak mencakup tujuh kelas; kelas hilang: {missing}.")

    base_dataset = BanknoteROIDataset(samples, training=training, input_size=input_size)
    selected_indices = tuple(range(len(samples)))
    if undersample_dominant:
        if not training:
            raise CNNDatasetError("Undersampling hanya boleh diterapkan pada split training.")
        selected_indices = select_undersampled_indices(
            labels, dominant_class_ids=dominant_class_ids, seed=seed
        )
        dataset: Dataset = Subset(base_dataset, list(selected_indices))
    else:
        dataset = base_dataset
    selected_labels = labels[np.asarray(selected_indices, dtype=np.int64)]
    counts_after = {
        class_id: int(np.sum(selected_labels == class_id))
        for class_id in sorted(YOLO_CLASS_TO_NOMINAL)
    }
    return CNNDatasetBuildResult(
        dataset=dataset,
        samples_before_sampling=len(samples),
        samples_after_sampling=len(selected_indices),
        class_counts_before=counts_before,
        class_counts_after=counts_after,
        skipped_small_boxes=skipped_small,
    )
