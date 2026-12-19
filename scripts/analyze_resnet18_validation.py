"""Evaluate ResNet18 on the validation split and export misclassified ROIs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.resnet18_trainer import load_resnet18_checkpoint
from src.pipeline.cnn_dataset_builder import build_cnn_dataset


CLASS_NAMES = {
    0: "Rp1.000",
    1: "Rp10.000",
    2: "Rp100.000",
    3: "Rp2.000",
    4: "Rp20.000",
    5: "Rp5.000",
    6: "Rp50.000",
}

CLASS_IDS = tuple(sorted(CLASS_NAMES))

DEFAULT_SPLIT_DIR = PROJECT_ROOT / "data" / "splits" / "valid"
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "models" / "resnet18_model" / "rupiah_resnet18.pth"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "resnet18_validation"

DEFAULT_BATCH_SIZE = 16
DEFAULT_CONFIDENCE_THRESHOLD = 0.70


class ValidationAnalyzerError(RuntimeError):
    """Raised when validation analysis cannot be completed."""


def evaluate_predictions(
    y_true: list[int] | np.ndarray,
    logits: np.ndarray,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    """Calculate seven-class metrics and identify misclassified samples."""

    labels = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(logits, dtype=np.float64)

    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("y_true harus berupa array satu dimensi dan tidak kosong.")

    if scores.ndim != 2:
        raise ValueError("logits harus berupa array dua dimensi.")

    if scores.shape[0] != labels.size:
        raise ValueError("Jumlah baris logits harus sama dengan jumlah label.")

    if scores.shape[1] != len(CLASS_IDS):
        raise ValueError(
            f"Logits harus memiliki {len(CLASS_IDS)} kolom kelas."
        )

    if not np.isfinite(scores).all():
        raise ValueError("Logits mengandung nilai NaN atau infinity.")

    if not np.isfinite(labels).all():
        raise ValueError("Label mengandung nilai tidak valid.")

    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("Confidence threshold harus berada pada rentang 0 sampai 1.")

    if not np.isin(labels, CLASS_IDS).all():
        raise ValueError("Ditemukan class ID yang tidak dikenal.")

    shifted = scores - scores.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)

    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    would_be_unknown = confidences < confidence_threshold

    report = classification_report(
        labels,
        predictions,
        labels=list(CLASS_IDS),
        target_names=[CLASS_NAMES[class_id] for class_id in CLASS_IDS],
        output_dict=True,
        zero_division=0,
    )

    return {
        "y_true": labels,
        "y_pred": predictions,
        "confidences": confidences,
        "would_be_unknown": would_be_unknown,
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(
            precision_score(
                labels,
                predictions,
                labels=list(CLASS_IDS),
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                labels,
                predictions,
                labels=list(CLASS_IDS),
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=list(CLASS_IDS),
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                labels,
                predictions,
                labels=list(CLASS_IDS),
                average="weighted",
                zero_division=0,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=list(CLASS_IDS),
        ),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically."""

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)

        temporary_path.replace(path)

    except OSError as exc:
        raise ValidationAnalyzerError(
            f"Gagal menulis JSON report: {path}: {exc}"
        ) from exc


def _write_confusion_matrix(path: Path, matrix: np.ndarray) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(
                ["actual/predicted"]
                + [CLASS_NAMES[class_id] for class_id in CLASS_IDS]
            )

            for index, row in enumerate(matrix):
                writer.writerow([CLASS_NAMES[CLASS_IDS[index]], *row.tolist()])

    except OSError as exc:
        raise ValidationAnalyzerError(
            f"Gagal menulis confusion matrix: {path}: {exc}"
        ) from exc


def _save_roi_crop(
    dataset: Any,
    sample: Any,
    destination: Path,
) -> None:
    """Save a misclassified ROI using the dataset's own preprocessing."""

    try:
        image_bgr = dataset._read_preprocessed(sample.image_path)

        if image_bgr is None or not isinstance(image_bgr, np.ndarray):
            raise ValidationAnalyzerError(
                f"Preprocessing menghasilkan gambar tidak valid: {sample.image_path}"
            )

        x1, y1, x2, y2 = sample.box
        height, width = image_bgr.shape[:2]

        x1 = max(0, min(int(x1), width))
        x2 = max(0, min(int(x2), width))
        y1 = max(0, min(int(y1), height))
        y2 = max(0, min(int(y2), height))

        if x2 <= x1 or y2 <= y1:
            raise ValidationAnalyzerError(
                f"Bounding box tidak valid untuk ROI: {sample.image_path}"
            )

        crop = image_bgr[y1:y2, x1:x2]

        if crop.size == 0:
            raise ValidationAnalyzerError(
                f"Crop ROI kosong: {sample.image_path}"
            )

        destination.parent.mkdir(parents=True, exist_ok=True)

        if not cv2.imwrite(str(destination), crop):
            raise ValidationAnalyzerError(
                f"OpenCV gagal menyimpan crop: {destination}"
            )

    except ValidationAnalyzerError:
        raise
    except Exception as exc:
        raise ValidationAnalyzerError(
            f"Gagal membuat crop dari {sample.image_path}: {exc}"
        ) from exc


def _write_misclassified_csv(
    path: Path,
    records: list[dict[str, Any]],
) -> None:
    fieldnames = [
        "sample_index",
        "image_path",
        "x1",
        "y1",
        "x2",
        "y2",
        "actual_class_id",
        "actual_nominal",
        "predicted_class_id",
        "predicted_nominal",
        "confidence",
        "would_be_unknown",
        "roi_image_path",
    ]

    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

    except OSError as exc:
        raise ValidationAnalyzerError(
            f"Gagal menulis misclassified ROI manifest: {path}: {exc}"
        ) from exc


def analyze_validation(
    split_dir: Path = DEFAULT_SPLIT_DIR,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    device: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    """Run ResNet18 evaluation exclusively against the supplied split."""

    split_dir = Path(split_dir)
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)

    if not split_dir.is_dir():
        raise ValidationAnalyzerError(
            f"Validation split tidak ditemukan: {split_dir}"
        )

    if split_dir.name.lower() != "valid":
        raise ValidationAnalyzerError(
            "Evaluator ini hanya boleh menggunakan folder split bernama 'valid'."
        )

    if not checkpoint_path.is_file():
        raise ValidationAnalyzerError(
            f"Checkpoint ResNet18 tidak ditemukan: {checkpoint_path}"
        )

    if batch_size < 1:
        raise ValueError("batch_size minimal 1.")

    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("Confidence threshold harus berada pada rentang 0 sampai 1.")

    selected_device = device or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if selected_device.startswith("cuda") and not torch.cuda.is_available():
        raise ValidationAnalyzerError(
            "CUDA diminta, tetapi CUDA tidak tersedia."
        )

    try:
        build_result = build_cnn_dataset(
            split_dir,
            training=False,
            undersample_dominant=False,
        )

        dataset = build_result.dataset

        if len(dataset) == 0:
            raise ValidationAnalyzerError(
                "Dataset validation tidak menghasilkan ROI."
            )

        samples = getattr(dataset, "samples", None)

        if samples is None or len(samples) != len(dataset):
            raise ValidationAnalyzerError(
                "Dataset tidak menyediakan metadata ROI yang sesuai."
            )

        model, checkpoint_payload = load_resnet18_checkpoint(
            checkpoint_path,
            device=selected_device,
        )

        model.eval()

        data_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            drop_last=False,
        )

        all_labels: list[int] = []
        all_logits: list[np.ndarray] = []

        sample_offset = 0

        with torch.inference_mode():
            for images, labels in data_loader:
                if not isinstance(images, torch.Tensor):
                    raise ValidationAnalyzerError(
                        "DataLoader menghasilkan batch image yang tidak valid."
                    )

                images = images.to(selected_device)
                logits = model(images)

                if not isinstance(logits, torch.Tensor):
                    raise ValidationAnalyzerError(
                        "Model tidak menghasilkan Tensor logits."
                    )

                if logits.ndim != 2 or logits.shape[1] != len(CLASS_IDS):
                    raise ValidationAnalyzerError(
                        "Output model tidak sesuai dengan tujuh kelas."
                    )

                if not torch.isfinite(logits).all():
                    raise ValidationAnalyzerError(
                        "Model menghasilkan logits NaN atau infinity."
                    )

                batch_labels = labels.detach().cpu().numpy().astype(np.int64)
                batch_logits = logits.detach().cpu().numpy()

                for label in batch_labels:
                    if sample_offset >= len(samples):
                        raise ValidationAnalyzerError(
                            "Jumlah output DataLoader melebihi metadata ROI."
                        )

                    if int(label) != int(samples[sample_offset].class_id):
                        raise ValidationAnalyzerError(
                            "Urutan label DataLoader tidak cocok dengan metadata ROI."
                        )

                    sample_offset += 1

                all_labels.extend(batch_labels.tolist())
                all_logits.extend(batch_logits)

        if sample_offset != len(samples):
            raise ValidationAnalyzerError(
                "Jumlah ROI yang dievaluasi tidak cocok dengan metadata dataset."
            )

        logits_array = np.asarray(all_logits, dtype=np.float64)

        metrics = evaluate_predictions(
            all_labels,
            logits_array,
            confidence_threshold,
        )

        roi_output_dir = output_dir / "misclassified_rois"
        misclassified_records: list[dict[str, Any]] = []

        y_true = metrics["y_true"]
        y_pred = metrics["y_pred"]
        confidences = metrics["confidences"]
        unknown_flags = metrics["would_be_unknown"]

        for index, (actual, predicted) in enumerate(zip(y_true, y_pred)):
            if int(actual) == int(predicted):
                continue

            sample = samples[index]
            x1, y1, x2, y2 = sample.box

            crop_filename = (
                f"roi_{index:05d}"
                f"_true_{int(actual)}"
                f"_pred_{int(predicted)}.png"
            )
            crop_path = roi_output_dir / crop_filename

            _save_roi_crop(dataset, sample, crop_path)

            misclassified_records.append(
                {
                    "sample_index": index,
                    "image_path": str(sample.image_path),
                    "x1": int(x1),
                    "y1": int(y1),
                    "x2": int(x2),
                    "y2": int(y2),
                    "actual_class_id": int(actual),
                    "actual_nominal": CLASS_NAMES[int(actual)],
                    "predicted_class_id": int(predicted),
                    "predicted_nominal": CLASS_NAMES[int(predicted)],
                    "confidence": float(confidences[index]),
                    "would_be_unknown": bool(unknown_flags[index]),
                    "roi_image_path": str(crop_path),
                }
            )

        report = {
            "model": "ResNet18",
            "split": "valid",
            "split_dir": str(split_dir),
            "checkpoint": str(checkpoint_path),
            "device": selected_device,
            "input_size": checkpoint_payload.get("input_size"),
            "confidence_threshold": confidence_threshold,
            "evaluation_mode": "seven_class_argmax_before_unknown_rejection",
            "total_roi": len(y_true),
            "misclassified_roi": len(misclassified_records),
            "correct_roi": len(y_true) - len(misclassified_records),
            "unknown_by_threshold": int(unknown_flags.sum()),
            "accuracy": metrics["accuracy"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "classification_report": metrics["classification_report"],
        }

        output_dir.mkdir(parents=True, exist_ok=True)

        _write_json(
            output_dir / "validation_report.json",
            report,
        )

        _write_confusion_matrix(
            output_dir / "confusion_matrix.csv",
            metrics["confusion_matrix"],
        )

        _write_misclassified_csv(
            output_dir / "misclassified_rois.csv",
            misclassified_records,
        )

        return {
            "report": report,
            "misclassified": misclassified_records,
            "output_dir": output_dir,
        }

    except (ValidationAnalyzerError, ValueError):
        raise
    except Exception as exc:
        raise ValidationAnalyzerError(
            f"Analisis validation gagal: {exc}"
        ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ResNet18 using validation split only."
    )

    parser.add_argument(
        "--split-dir",
        type=Path,
        default=DEFAULT_SPLIT_DIR,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default=None,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        result = analyze_validation(
            split_dir=args.split_dir,
            checkpoint_path=args.checkpoint,
            output_dir=args.output_dir,
            device=args.device,
            batch_size=args.batch_size,
            confidence_threshold=args.confidence_threshold,
        )

        report = result["report"]

        print("\nRESNET18 VALIDATION ANALYSIS")
        print(f"Device              : {report['device']}")
        print(f"Total ROI           : {report['total_roi']}")
        print(f"Correct ROI         : {report['correct_roi']}")
        print(f"Misclassified ROI   : {report['misclassified_roi']}")
        print(f"Unknown by threshold: {report['unknown_by_threshold']}")
        print(f"Accuracy            : {report['accuracy']:.4%}")
        print(f"Macro Precision     : {report['macro_precision']:.4%}")
        print(f"Macro Recall        : {report['macro_recall']:.4%}")
        print(f"Macro F1            : {report['macro_f1']:.4%}")
        print(f"Weighted F1         : {report['weighted_f1']:.4%}")
        print(f"Balanced Accuracy   : {report['balanced_accuracy']:.4%}")
        print(f"\nOutput directory    : {result['output_dir']}")

        return 0

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())