"""Build a class-agnostic YOLO detection dataset from existing seven-class labels."""
from __future__ import annotations

from pathlib import Path
import shutil
import tempfile

from config.settings import SPLITS_DIR


class YOLODatasetBuildError(RuntimeError):
    """Raised when source split data is incomplete or unsafe to convert."""


def build_class_agnostic_dataset(
    source_root: str | Path = SPLITS_DIR,
    output_root: str | Path | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    """Copy train/valid images and collapse every valid class ID (0..6) to class 0.

    The source dataset is read-only. Test split is intentionally not copied.
    """
    source = Path(source_root).resolve()
    if output_root is None:
        output = source.parent / "yolo_detection"
    else:
        output = Path(output_root).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise YOLODatasetBuildError("source_root dan output_root tidak boleh saling bertumpang tindih.")
    if not source.is_dir():
        raise YOLODatasetBuildError(f"Source split tidak ditemukan: {source}")
    if output.exists() and not overwrite:
        raise YOLODatasetBuildError(f"Output sudah ada: {output}; gunakan overwrite=True setelah memeriksa isinya.")

    temp_parent = output.parent
    temp_parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=temp_parent))
    try:
        for split in ("train", "valid"):
            image_dir = source / split / "images"
            label_dir = source / split / "labels"
            if not image_dir.is_dir() or not label_dir.is_dir():
                raise YOLODatasetBuildError(f"Folder images/labels tidak lengkap untuk split {split}.")
            target_images = temp_dir / split / "images"
            target_labels = temp_dir / split / "labels"
            target_images.mkdir(parents=True)
            target_labels.mkdir(parents=True)
            images = sorted(p for p in image_dir.iterdir() if p.is_file())
            if not images:
                raise YOLODatasetBuildError(f"Tidak ada gambar pada split {split}.")
            for image_path in images:
                label_path = label_dir / f"{image_path.stem}.txt"
                if not label_path.is_file():
                    raise YOLODatasetBuildError(f"Label tidak ditemukan: {label_path}")
                converted: list[str] = []
                try:
                    lines = label_path.read_text(encoding="utf-8").splitlines()
                    for line_number, line in enumerate(lines, start=1):
                        parts = line.split()
                        if len(parts) != 5:
                            raise ValueError(f"baris {line_number}: harus memiliki 5 kolom")
                        class_text, *coordinates = parts
                        class_id = int(class_text)
                        values = [float(value) for value in coordinates]
                        if class_id not in range(7):
                            raise ValueError(f"baris {line_number}: class ID di luar 0..6")
                        if any(not 0.0 <= value <= 1.0 for value in values):
                            raise ValueError(f"baris {line_number}: koordinat di luar 0..1")
                        if values[2] <= 0.0 or values[3] <= 0.0:
                            raise ValueError(f"baris {line_number}: lebar/tinggi harus positif")
                        converted.append("0 " + " ".join(f"{value:.8f}" for value in values))
                except (OSError, UnicodeError, ValueError) as exc:
                    raise YOLODatasetBuildError(f"Label invalid {label_path}: {exc}") from exc
                shutil.copy2(image_path, target_images / image_path.name)
                (target_labels / label_path.name).write_text(
                    "\n".join(converted) + ("\n" if converted else ""), encoding="utf-8"
                )
        yaml_text = (
            f"path: {output.as_posix()}\n"
            "train: train/images\n"
            "val: valid/images\n"
            "names:\n"
            "  0: banknote\n"
        )
        (temp_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
        if output.exists():
            shutil.rmtree(output)
        temp_dir.replace(output)
        return output
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=False)
        raise
