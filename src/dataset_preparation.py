"""Leakage-aware dataset preparation for the Rupiah Recognition project."""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from config.class_labels import YOLO_CLASS_TO_NOMINAL
from config.settings import SUPPORTED_IMAGE_EXTENSIONS

SPLIT_NAMES = ("train", "valid", "test")
SPLIT_RATIOS = {"train": 0.70, "valid": 0.15, "test": 0.15}
_ROBOFLOW_SUFFIX = re.compile(r"(?:_jpg)?\.rf\.[0-9a-fA-F]{16,64}$")


class DatasetPreparationError(Exception):
    """Raised when the dataset cannot be prepared safely."""


@dataclass(frozen=True)
class ImageRecord:
    source_path: Path
    label_path: Path
    relative_path: str
    source_key: str
    sha256: str
    classes: frozenset[int]
    normalized_label: str


@dataclass
class SourceGroup:
    source_key: str
    records: list[ImageRecord]
    class_image_counts: list[int]

    @property
    def size(self) -> int:
        return len(self.records)


def source_key_from_path(relative_path: str) -> str:
    """Collapse Roboflow image variants to a shared source key."""
    path = Path(relative_path)
    stem = path.stem
    cleaned = _ROBOFLOW_SUFFIX.sub("", stem)
    if cleaned != stem:
        if cleaned.endswith("_jpg"):
            cleaned = cleaned[:-4]
        elif cleaned.endswith("_png"):
            cleaned = cleaned[:-4]
        return cleaned or stem
    # Non-Roboflow names are unique by relative path to avoid accidental grouping.
    return f"{path.parent.as_posix()}::{stem}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise DatasetPreparationError(f"Gagal membaca file gambar '{path}': {exc}") from exc
    return digest.hexdigest()


def _normalize_yolo_label(path: Path) -> tuple[str, frozenset[int]]:
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise DatasetPreparationError(f"Gagal membaca label '{path}': {exc}") from exc

    normalized_lines: list[str] = []
    classes: set[int] = set()
    for line_number, raw_line in enumerate(raw.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise DatasetPreparationError(
                f"Format label tidak valid: {path}:{line_number}; harus 5 kolom YOLO."
            )
        try:
            class_value = float(parts[0])
            coords = [float(value) for value in parts[1:]]
        except ValueError as exc:
            raise DatasetPreparationError(
                f"Nilai non-numerik pada label: {path}:{line_number}."
            ) from exc
        if not class_value.is_integer():
            raise DatasetPreparationError(f"Class ID bukan integer: {path}:{line_number}.")
        class_id = int(class_value)
        if class_id not in YOLO_CLASS_TO_NOMINAL:
            raise DatasetPreparationError(
                f"Class ID {class_id} di luar rentang pada {path}:{line_number}."
            )
        if not all(0.0 <= value <= 1.0 for value in coords):
            raise DatasetPreparationError(
                f"Koordinat YOLO harus berada pada rentang 0..1: {path}:{line_number}."
            )
        if coords[2] <= 0.0 or coords[3] <= 0.0:
            raise DatasetPreparationError(
                f"Lebar/tinggi bounding box harus positif: {path}:{line_number}."
            )
        center_x, center_y, box_width, box_height = coords
        if (center_x - box_width / 2 < -1e-9 or center_x + box_width / 2 > 1 + 1e-9
                or center_y - box_height / 2 < -1e-9 or center_y + box_height / 2 > 1 + 1e-9):
            raise DatasetPreparationError(
                f"Bounding box melewati batas gambar: {path}:{line_number}."
            )
        classes.add(class_id)
        normalized_lines.append(" ".join([str(class_id), *(format(v, ".10g") for v in coords)]))

    # Order-insensitive comparison prevents duplicate image copies with reordered labels
    # from being treated as conflicting annotations.
    return "\n".join(sorted(normalized_lines)), frozenset(classes)


def _labels_equivalent(label_a: str, label_b: str, tolerance: float = 0.001) -> bool:
    """Compare YOLO boxes independent of line order and tiny coordinate drift."""
    if tolerance < 0:
        raise ValueError("tolerance tidak boleh negatif")

    def parse(label: str) -> list[tuple[int, tuple[float, float, float, float]]]:
        parsed: list[tuple[int, tuple[float, float, float, float]]] = []
        for line in label.splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError("normalized YOLO label harus memiliki 5 kolom")
            parsed.append((int(parts[0]), tuple(float(value) for value in parts[1:])))
        return parsed

    boxes_a = parse(label_a)
    unmatched = parse(label_b)
    if len(boxes_a) != len(unmatched):
        return False

    # Match one-to-one by class and all four normalized coordinates.
    for class_a, coords_a in boxes_a:
        match_index = next((index for index, (class_b, coords_b) in enumerate(unmatched)
                            if class_a == class_b and all(
                                abs(a - b) <= tolerance + 1e-12
                                for a, b in zip(coords_a, coords_b)
                            )), None)
        if match_index is None:
            return False
        unmatched.pop(match_index)
    return not unmatched


def _find_label_path(image_path: Path, dataset_root: Path) -> Path:
    try:
        relative = image_path.relative_to(dataset_root)
    except ValueError as exc:
        raise DatasetPreparationError(f"Gambar berada di luar dataset root: {image_path}") from exc
    parts = list(relative.parts)
    try:
        image_index = parts.index("images")
    except ValueError as exc:
        raise DatasetPreparationError(
            f"Direktori gambar harus berada di bawah folder 'images': {relative}"
        ) from exc
    parts[image_index] = "labels"
    label_path = dataset_root.joinpath(*parts).with_suffix(".txt")
    if not label_path.is_file():
        raise DatasetPreparationError(f"Label pasangan tidak ditemukan: {label_path}")
    return label_path


def discover_records(dataset_root: Path) -> tuple[list[ImageRecord], list[dict]]:
    dataset_root = Path(dataset_root).expanduser().resolve()
    if not dataset_root.is_dir():
        raise DatasetPreparationError(f"Dataset root bukan direktori: {dataset_root}")

    image_paths = sorted(
        path for path in dataset_root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        and "images" in path.relative_to(dataset_root).parts
    )
    if not image_paths:
        raise DatasetPreparationError(
            f"Tidak ada gambar ditemukan di bawah folder images: {dataset_root}"
        )

    candidates: list[ImageRecord] = []
    for image_path in image_paths:
        label_path = _find_label_path(image_path, dataset_root)
        normalized_label, classes = _normalize_yolo_label(label_path)
        relative = image_path.relative_to(dataset_root).as_posix()
        candidates.append(ImageRecord(
            source_path=image_path,
            label_path=label_path,
            relative_path=relative,
            source_key=source_key_from_path(relative),
            sha256=_sha256(image_path),
            classes=classes,
            normalized_label=normalized_label,
        ))

    # Deduplicate byte-identical images. Equivalent boxes may differ by <=0.001
    # normalized coordinate units; genuinely conflicting annotations fail closed.
    by_hash: dict[str, ImageRecord] = {}
    duplicate_groups: list[dict] = []
    for record in candidates:
        existing = by_hash.get(record.sha256)
        if existing is None:
            by_hash[record.sha256] = record
            continue
        if not _labels_equivalent(existing.normalized_label, record.normalized_label):
            raise DatasetPreparationError(
                "Ditemukan gambar identik dengan anotasi berbeda: "
                f"'{existing.relative_path}' dan '{record.relative_path}'. "
                "Periksa anotasi sebelum melanjutkan."
            )
        duplicate_groups.append({
            "sha256": record.sha256,
            "kept": existing.relative_path,
            "excluded": record.relative_path,
        })

    records = list(by_hash.values())
    records.sort(key=lambda item: item.relative_path)
    return records, duplicate_groups


def build_source_groups(records: Iterable[ImageRecord]) -> list[SourceGroup]:
    grouped: dict[str, list[ImageRecord]] = {}
    for record in records:
        grouped.setdefault(record.source_key, []).append(record)
    groups: list[SourceGroup] = []
    for key, group_records in sorted(grouped.items()):
        class_counts = [
            sum(class_id in record.classes for record in group_records)
            for class_id in sorted(YOLO_CLASS_TO_NOMINAL)
        ]
        groups.append(SourceGroup(key, sorted(group_records, key=lambda x: x.relative_path), class_counts))
    return groups


def _objective(current: list[list[int]], targets: list[list[float]]) -> float:
    score = 0.0
    for split_index in range(3):
        for feature_index, target in enumerate(targets[split_index]):
            denominator = max(target, 1.0)
            score += ((current[split_index][feature_index] - target) / denominator) ** 2
    return score


def stratified_group_split(
    groups: list[SourceGroup], seed: int = 42, restarts: int = 32
) -> dict[str, list[SourceGroup]]:
    if not groups:
        raise DatasetPreparationError("Tidak ada source group untuk dibagi.")
    if seed < 0:
        raise DatasetPreparationError("Seed harus berupa integer non-negatif.")
    if restarts < 1:
        raise DatasetPreparationError("Jumlah restarts minimal 1.")

    class_totals = [sum(group.class_image_counts[i] for group in groups) for i in range(7)]
    missing_global = [i for i, total in enumerate(class_totals) if total == 0]
    if missing_global:
        raise DatasetPreparationError(f"Dataset tidak memuat kelas: {missing_global}")

    feature_vectors = [[group.size, *group.class_image_counts] for group in groups]
    totals = [sum(vector[i] for vector in feature_vectors) for i in range(8)]
    targets = [[totals[i] * SPLIT_RATIOS[name] for i in range(8)] for name in SPLIT_NAMES]

    best_assignment: list[int] | None = None
    best_score = float("inf")
    base_rng = random.Random(seed)

    for attempt in range(restarts):
        rng = random.Random(base_rng.randrange(0, 2**32))
        shuffled = list(range(len(groups)))
        rng.shuffle(shuffled)
        # Rare-class groups first; large groups break ties to reduce indivisible-group skew.
        shuffled.sort(key=lambda index: (
            -max((1.0 / class_totals[c] for c, count in enumerate(groups[index].class_image_counts) if count), default=0.0),
            -groups[index].size,
        ))
        current = [[0] * 8 for _ in range(3)]
        assignment = [-1] * len(groups)

        # Seed each subset with source groups that cover missing, rare classes.
        # This prevents a size-only greedy choice from leaving a class absent.
        class_group_indices = {
            class_id: [idx for idx, group in enumerate(groups) if group.class_image_counts[class_id] > 0]
            for class_id in range(7)
        }
        rare_classes = sorted(range(7), key=lambda class_id: len(class_group_indices[class_id]))
        for class_id in rare_classes:
            for split_index in range(3):
                if current[split_index][class_id + 1] > 0:
                    continue
                available = [idx for idx in class_group_indices[class_id] if assignment[idx] == -1]
                if not available:
                    continue
                # Prefer groups that simultaneously cover other currently missing classes.
                def seed_score(idx: int) -> tuple[float, int]:
                    coverage = sum(
                        1.0 / max(len(class_group_indices[c]), 1)
                        for c in range(7)
                        if groups[idx].class_image_counts[c] > 0 and current[split_index][c + 1] == 0
                    )
                    return (-coverage, groups[idx].size)
                available.sort(key=seed_score)
                best_seed_score = seed_score(available[0])
                tied_seeds = [idx for idx in available if seed_score(idx) == best_seed_score]
                chosen_group = rng.choice(tied_seeds)
                assignment[chosen_group] = split_index
                current[split_index] = [a + b for a, b in zip(current[split_index], feature_vectors[chosen_group])]

        for group_index in shuffled:
            if assignment[group_index] != -1:
                continue
            vector = feature_vectors[group_index]
            candidate_scores: list[tuple[float, int]] = []
            for split_index in range(3):
                current[split_index] = [a + b for a, b in zip(current[split_index], vector)]
                candidate_scores.append((_objective(current, targets), split_index))
                current[split_index] = [a - b for a, b in zip(current[split_index], vector)]
            minimum = min(score for score, _ in candidate_scores)
            tied = [split for score, split in candidate_scores if abs(score - minimum) < 1e-12]
            chosen = rng.choice(tied)
            assignment[group_index] = chosen
            current[chosen] = [a + b for a, b in zip(current[chosen], vector)]

        # Keep only assignments that satisfy seven-class coverage in all subsets.
        complete_coverage = all(
            all(current[split_index][class_id + 1] > 0 for class_id in range(7))
            for split_index in range(3)
        )
        if not complete_coverage:
            continue
        score = _objective(current, targets)
        if score < best_score:
            best_score, best_assignment = score, assignment

    if best_assignment is None:
        raise DatasetPreparationError(
            "Tidak ditemukan pembagian source group yang memenuhi seluruh kelas pada "
            "train/valid/test. Periksa jumlah source group unik per kelas dan kemungkinan "
            "beberapa kelas hanya muncul pada source group yang sama."
        )
    result = {name: [] for name in SPLIT_NAMES}
    for group, split_index in zip(groups, best_assignment):
        result[SPLIT_NAMES[split_index]].append(group)

    # All seven denominations must be represented in every subset.
    absent: dict[str, list[int]] = {}
    for split_name, split_groups in result.items():
        counts = [sum(g.class_image_counts[i] for g in split_groups) for i in range(7)]
        absent[split_name] = [i for i, count in enumerate(counts) if count == 0]
    invalid = {name: classes for name, classes in absent.items() if classes}
    if invalid:
        raise DatasetPreparationError(
            "Pembagian group tidak dapat mempertahankan seluruh kelas pada setiap split. "
            f"Kelas yang hilang: {invalid}. Periksa jumlah source group per kelas; "
            "jangan menurunkan batas grouping untuk memaksakan split."
        )
    return result


def _write_split_tree(
    split_root: Path,
    dataset_root: Path,
    split_groups: dict[str, list[SourceGroup]],
    duplicate_groups: list[dict],
    seed: int,
) -> dict:
    manifest_records: list[dict] = []
    split_summary: dict[str, dict] = {}
    for split_name in SPLIT_NAMES:
        image_dir = split_root / split_name / "images"
        label_dir = split_root / split_name / "labels"
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        class_image_counts = [0] * 7
        image_count = 0
        annotation_counts = [0] * 7
        for group in split_groups[split_name]:
            for record in group.records:
                destination_image = image_dir / record.source_path.name
                destination_label = label_dir / f"{record.source_path.stem}.txt"
                if destination_image.exists() or destination_label.exists():
                    raise DatasetPreparationError(
                        f"Nama file output bentrok pada split {split_name}: {record.source_path.name}"
                    )
                try:
                    shutil.copy2(record.source_path, destination_image)
                    shutil.copy2(record.label_path, destination_label)
                except OSError as exc:
                    raise DatasetPreparationError(
                        f"Gagal menyalin pasangan gambar/label '{record.relative_path}': {exc}"
                    ) from exc
                image_count += 1
                for class_id in record.classes:
                    class_image_counts[class_id] += 1
                for line in record.normalized_label.splitlines():
                    if line:
                        annotation_counts[int(line.split()[0])] += 1
                manifest_records.append({
                    "split": split_name,
                    "source_key": group.source_key,
                    "image": record.relative_path,
                    "label": record.label_path.relative_to(dataset_root).as_posix(),
                    "sha256": record.sha256,
                    "classes": sorted(record.classes),
                    "output_image": f"{split_name}/images/{destination_image.name}",
                    "output_label": f"{split_name}/labels/{destination_label.name}",
                })
        split_summary[split_name] = {
            "images": image_count,
            "source_groups": len(split_groups[split_name]),
            "images_containing_class": {str(i): class_image_counts[i] for i in range(7)},
            "annotations_per_class": {str(i): annotation_counts[i] for i in range(7)},
        }

    return {
        "schema_version": 1,
        "seed": seed,
        "target_ratios": SPLIT_RATIOS,
        "dataset_root": str(dataset_root),
        "total_images_after_deduplication": len(manifest_records),
        "total_source_groups": sum(len(value) for value in split_groups.values()),
        "splits": split_summary,
        "excluded_exact_duplicates": duplicate_groups,
        "records": manifest_records,
        "grouping_note": (
            "Roboflow filename suffix grouping is a heuristic, not proof of source lineage. "
            "Files without a recognized Roboflow suffix are treated as independent sources."
        ),
    }


def prepare_dataset(
    dataset_root: Path,
    output_dir: Path,
    manifest_path: Path,
    seed: int = 42,
    restarts: int = 32,
    overwrite: bool = False,
) -> dict:
    dataset_root = Path(dataset_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    manifest_path = Path(manifest_path).expanduser().resolve()
    if output_dir == dataset_root or dataset_root in output_dir.parents:
        raise DatasetPreparationError("Output split tidak boleh berada di dalam dataset mentah.")
    if output_dir.exists() and not overwrite:
        raise DatasetPreparationError(
            f"Output sudah ada: {output_dir}. Gunakan --overwrite setelah memeriksa isinya."
        )
    if manifest_path.exists() and not overwrite:
        raise DatasetPreparationError(
            f"Manifest sudah ada: {manifest_path}. Gunakan --overwrite setelah memeriksa isinya."
        )

    records, duplicates = discover_records(dataset_root)
    groups = build_source_groups(records)
    split_groups = stratified_group_split(groups, seed=seed, restarts=restarts)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_parent = output_dir.parent
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.stage3-", dir=temp_parent))
    temp_split = temp_dir / "splits"
    temp_manifest = temp_dir / "split_manifest.json"
    backup_dir = temp_dir / "previous_splits"
    backup_manifest = temp_dir / "previous_manifest.json"
    try:
        manifest = _write_split_tree(temp_split, dataset_root, split_groups, duplicates, seed)
        temp_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        if output_dir.exists():
            os.replace(output_dir, backup_dir)
        if manifest_path.exists():
            os.replace(manifest_path, backup_manifest)
        try:
            os.replace(temp_split, output_dir)
            os.replace(temp_manifest, manifest_path)
        except OSError:
            if output_dir.exists():
                shutil.rmtree(output_dir, ignore_errors=False)
            if manifest_path.exists():
                manifest_path.unlink()
            if backup_dir.exists():
                os.replace(backup_dir, output_dir)
            if backup_manifest.exists():
                os.replace(backup_manifest, manifest_path)
            raise
        return manifest
    except (OSError, DatasetPreparationError) as exc:
        if isinstance(exc, DatasetPreparationError):
            raise
        raise DatasetPreparationError(f"Gagal menulis hasil Stage 3: {exc}") from exc
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
