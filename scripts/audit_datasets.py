from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import numpy as np

LOGGER = logging.getLogger("dataset_audit")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
YOLO_CLASS_NAMES = {
    0: "Rp1k",
    1: "Rp10k",
    2: "Rp100k",
    3: "Rp2k",
    4: "Rp20k",
    5: "Rp5k",
    6: "Rp50k",
}
CLASS_ALIASES = {
    "1k": "Rp1k", "rp1k": "Rp1k", "1000": "Rp1k", "rp1000": "Rp1k",
    "2k": "Rp2k", "rp2k": "Rp2k", "2000": "Rp2k", "rp2000": "Rp2k",
    "5k": "Rp5k", "rp5k": "Rp5k", "5000": "Rp5k", "rp5000": "Rp5k",
    "10k": "Rp10k", "rp10k": "Rp10k", "10000": "Rp10k", "rp10000": "Rp10k",
    "20k": "Rp20k", "rp20k": "Rp20k", "20000": "Rp20k", "rp20000": "Rp20k",
    "50k": "Rp50k", "rp50k": "Rp50k", "50000": "Rp50k", "rp50000": "Rp50k",
    "100k": "Rp100k", "rp100k": "Rp100k", "100000": "Rp100k", "rp100000": "Rp100k",
}

@dataclass
class ImageRecord:
    archive: str
    member: str
    dataset_type: str
    class_name: str
    width: int | None
    height: int | None
    format: str | None
    sha256: str
    readable: bool
    mean_brightness: float | None
    brightness_std: float | None
    laplacian_variance: float | None
    paired_label: str
    label_rows: int | None
    invalid_label_rows: int | None
    error: str


def _normalise_class_name(value: str) -> str:
    token = re.sub(r"[^a-z0-9]", "", value.lower())
    return CLASS_ALIASES.get(token, "")


def _image_label_candidates(image_member: str) -> list[str]:
    path = PurePosixPath(image_member)
    parts = list(path.parts)
    candidates: list[str] = []
    for index, part in enumerate(parts):
        if part.lower() == "images":
            replaced = parts.copy()
            replaced[index] = "labels"
            candidates.append(str(PurePosixPath(*replaced).with_suffix(".txt")))
    candidates.append(str(path.with_suffix(".txt")))
    # Common Roboflow split structure: train/images/x.jpg -> train/labels/x.txt
    if len(parts) >= 3 and parts[-2].lower() == "images":
        candidates.append(str(PurePosixPath(*parts[:-2], "labels", path.stem + ".txt")))
    return list(dict.fromkeys(candidates))


def _parse_yolo_label(raw: bytes) -> tuple[int, int, list[str]]:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return 0, 1, ["label file is not valid UTF-8"]
    valid = 0
    invalid = 0
    errors: list[str] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        try:
            if len(fields) != 5:
                raise ValueError("expected 5 fields")
            class_id = int(fields[0])
            x, y, width, height = map(float, fields[1:])
            if class_id not in YOLO_CLASS_NAMES:
                raise ValueError(f"class id {class_id} is not in configured 0-6 mapping")
            if not all(np.isfinite(v) for v in (x, y, width, height)):
                raise ValueError("non-finite coordinate")
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
                raise ValueError("coordinates or dimensions outside normalized range")
            if x - width / 2 < -1e-6 or y - height / 2 < -1e-6 or x + width / 2 > 1 + 1e-6 or y + height / 2 > 1 + 1e-6:
                raise ValueError("bounding box extends outside image")
            valid += 1
        except (ValueError, OverflowError) as exc:
            invalid += 1
            errors.append(f"line {line_number}: {exc}")
    return valid, invalid, errors


def audit_archive(archive_path: Path) -> tuple[list[ImageRecord], dict[str, Any]]:
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive tidak ditemukan: {archive_path}")
    records: list[ImageRecord] = []
    summary: dict[str, Any] = {
        "archive": str(archive_path),
        "archive_bytes": archive_path.stat().st_size,
        "image_entries": 0,
        "readable_images": 0,
        "unreadable_images": 0,
        "dataset_type_counts": {},
        "class_image_counts": {},
        "yolo_object_counts": {},
        "label_files": 0,
        "valid_label_rows": 0,
        "invalid_label_rows": 0,
        "unpaired_images": 0,
        "duplicate_sha256_groups": [],
        "errors": [],
    }
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            names = {info.filename for info in infos}
            label_names = {
                info.filename for info in infos
                if PurePosixPath(info.filename).suffix.lower() == ".txt"
                and "labels" in [p.lower() for p in PurePosixPath(info.filename).parts]
            }
            summary["label_files"] = len(label_names)
            type_counts: Counter[str] = Counter()
            class_counts: Counter[str] = Counter()
            object_counts: Counter[str] = Counter()
            hashes: dict[str, list[str]] = defaultdict(list)

            for info in infos:
                member_path = PurePosixPath(info.filename)
                if member_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                summary["image_entries"] += 1
                parts = member_path.parts
                lower_parts = [p.lower() for p in parts]
                has_yolo_structure = any(p in {"images", "labels"} for p in lower_parts)
                parent_classes = [_normalise_class_name(p) for p in parts[:-1]]
                folder_class = next((name for name in reversed(parent_classes) if name), "")
                dataset_type = "yolo" if has_yolo_structure else ("class_folders" if folder_class else "unknown")
                class_name = folder_class or "unlabeled"

                try:
                    raw = zf.read(info)
                    digest = hashlib.sha256(raw).hexdigest()
                    hashes[digest].append(info.filename)
                    encoded = np.frombuffer(raw, dtype=np.uint8)
                    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                    if image is None or image.size == 0:
                        raise ValueError("OpenCV gagal membaca gambar")
                    height, width = image.shape[:2]
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    mean_brightness = float(np.mean(gray))
                    brightness_std = float(np.std(gray))
                    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    readable = True
                    error = ""
                    summary["readable_images"] += 1
                except (OSError, ValueError, cv2.error, MemoryError) as exc:
                    width = height = None
                    mean_brightness = brightness_std = lap_var = None
                    readable = False
                    error = str(exc)
                    summary["unreadable_images"] += 1
                    summary["errors"].append({"member": info.filename, "error": error})

                label_member = ""
                label_rows: int | None = None
                invalid_rows: int | None = None
                if dataset_type == "yolo":
                    for candidate in _image_label_candidates(info.filename):
                        if candidate in names:
                            label_member = candidate
                            break
                    if label_member:
                        try:
                            label_raw = zf.read(label_member)
                            valid_count, invalid_count, label_errors = _parse_yolo_label(label_raw)
                            label_rows = valid_count + invalid_count
                            invalid_rows = invalid_count
                            summary["valid_label_rows"] += valid_count
                            summary["invalid_label_rows"] += invalid_count
                            for line_error in label_errors:
                                summary["errors"].append({
                                    "member": label_member,
                                    "error": line_error,
                                })
                            # Object count uses configured YOLO mapping; count only valid rows.
                            for line in label_raw.decode("utf-8-sig", errors="replace").splitlines():
                                fields = line.split()
                                if len(fields) == 5:
                                    try:
                                        cid = int(fields[0])
                                        if cid in YOLO_CLASS_NAMES:
                                            object_counts[YOLO_CLASS_NAMES[cid]] += 1
                                    except ValueError:
                                        pass
                        except (OSError, RuntimeError, zipfile.BadZipFile) as exc:
                            label_rows, invalid_rows = 0, 1
                            summary["errors"].append({"member": label_member, "error": str(exc)})
                    else:
                        summary["unpaired_images"] += 1

                type_counts[dataset_type] += 1
                class_counts[class_name] += 1
                records.append(ImageRecord(
                    archive=archive_path.name,
                    member=info.filename,
                    dataset_type=dataset_type,
                    class_name=class_name,
                    width=width,
                    height=height,
                    format=member_path.suffix.lower().lstrip("."),
                    sha256=digest if "digest" in locals() else "",
                    readable=readable,
                    mean_brightness=mean_brightness,
                    brightness_std=brightness_std,
                    laplacian_variance=lap_var,
                    paired_label=label_member,
                    label_rows=label_rows,
                    invalid_label_rows=invalid_rows,
                    error=error,
                ))
                if "digest" in locals():
                    del digest

            summary["dataset_type_counts"] = dict(sorted(type_counts.items()))
            summary["class_image_counts"] = dict(sorted(class_counts.items()))
            summary["yolo_object_counts"] = dict(sorted(object_counts.items()))
            summary["duplicate_sha256_groups"] = [
                {"sha256": digest, "members": members, "count": len(members)}
                for digest, members in hashes.items() if len(members) > 1
            ]
    except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
        raise ValueError(f"Gagal membaca ZIP {archive_path}: {exc}") from exc
    return records, summary


def write_reports(records: list[ImageRecord], summaries: list[dict[str, Any]], output_dir: Path) -> None:
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "dataset_audit_summary.json"
        csv_path = output_dir / "dataset_audit_images.csv"
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump({"archives": summaries}, handle, indent=2, ensure_ascii=False)
        with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0]).keys()) if records else list(ImageRecord.__dataclass_fields__))
            writer.writeheader()
            for record in records:
                writer.writerow(asdict(record))
    except OSError as exc:
        raise OSError(f"Gagal menulis laporan ke {output_dir}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit dataset gambar dan anotasi YOLO dari file ZIP.")
    parser.add_argument("--yolo-zip", type=Path, required=True, help="ZIP dataset YOLO hasil Roboflow")
    parser.add_argument("--classification-zip", type=Path, required=True, help="ZIP dataset gambar berdasarkan folder kelas")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/dataset_audit"))
    args = parser.parse_args(argv)

    all_records: list[ImageRecord] = []
    summaries: list[dict[str, Any]] = []
    for archive in (args.yolo_zip, args.classification_zip):
        try:
            records, summary = audit_archive(archive)
            all_records.extend(records)
            summaries.append(summary)
        except (FileNotFoundError, ValueError) as exc:
            LOGGER.error("%s", exc)
            return 2
    try:
        write_reports(all_records, summaries, args.output_dir)
    except OSError as exc:
        LOGGER.error("%s", exc)
        return 3

    print(f"Audit selesai. Arsip: {len(summaries)}, gambar: {len(all_records)}")
    print(f"JSON : {args.output_dir / 'dataset_audit_summary.json'}")
    print(f"CSV  : {args.output_dir / 'dataset_audit_images.csv'}")
    for summary in summaries:
        print(
            f"- {Path(summary['archive']).name}: {summary['image_entries']} gambar, "
            f"{summary['readable_images']} terbaca, {summary['unreadable_images']} rusak, "
            f"{summary['invalid_label_rows']} baris label invalid, "
            f"{summary['unpaired_images']} gambar YOLO tanpa label"
        )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s: %(message)s")
    sys.exit(main())
