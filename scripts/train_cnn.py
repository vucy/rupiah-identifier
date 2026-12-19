"""Train ResNet18 on YOLO ground-truth ROIs.

Run from project root after train/valid/test splits exist:
    python scripts/train_cnn.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from torch.utils.data import DataLoader

from config.settings import SPLITS_DIR, RESNET18_MODEL_DIR
from src.classification.resnet18_trainer import (
    DEFAULT_RESNET18_CONFIG,
    train_resnet18,
)
from src.pipeline.cnn_dataset_builder import build_cnn_dataset


def main() -> int:
    try:
        train_result = build_cnn_dataset(
            SPLITS_DIR / "train",
            training=True,
            undersample_dominant=True,
            dominant_class_ids=(2, 3),  # class 2 = Rp100.000; class 3 = Rp2.000
            seed=DEFAULT_RESNET18_CONFIG.seed,
            input_size=DEFAULT_RESNET18_CONFIG.input_size,
        )
        valid_result = build_cnn_dataset(
            SPLITS_DIR / "valid",
            training=False,
            undersample_dominant=False,
            seed=DEFAULT_RESNET18_CONFIG.seed,
            input_size=DEFAULT_RESNET18_CONFIG.input_size,
        )
        print("Distribusi ROI training sebelum undersampling:", train_result.class_counts_before)
        print("Distribusi ROI training sesudah undersampling:", train_result.class_counts_after)
        print("Distribusi ROI validation (tidak diubah):", valid_result.class_counts_after)
        print(
            f"Train ROI: {train_result.samples_after_sampling}/{train_result.samples_before_sampling}; "
            f"validation ROI: {valid_result.samples_after_sampling}; "
            f"ROI kecil dilewati: train={train_result.skipped_small_boxes}, "
            f"valid={valid_result.skipped_small_boxes}"
        )

        config = DEFAULT_RESNET18_CONFIG
        train_loader = DataLoader(
            train_result.dataset, batch_size=config.batch_size, shuffle=True,
            num_workers=config.num_workers, pin_memory=True,
        )
        valid_loader = DataLoader(
            valid_result.dataset, batch_size=config.batch_size, shuffle=False,
            num_workers=config.num_workers, pin_memory=True,
        )
        RESNET18_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        checkpoint = RESNET18_MODEL_DIR / "rupiah_resnet18.pth"
        result = train_resnet18(
            train_loader,
            valid_loader,
            config=config,
            checkpoint_path=checkpoint,
            pretrained=True,
        )
        print("\nTRAINING RESNET18 SELESAI")
        print(f"Checkpoint              : {result.checkpoint_path}")
        print(f"Best epoch              : {result.best_epoch}/{result.epochs_completed}")
        print(f"Validation accuracy     : {result.best_validation_accuracy:.4%}")
        print(f"Validation macro F1     : {result.best_validation_macro_f1:.4%}")
        print(f"Validation balanced acc : {result.best_validation_balanced_accuracy:.4%}")
        print("Catatan: validation tidak di-undersample dan test split belum digunakan.")
        return 0
    except Exception as exc:
        print(f"Training CNN gagal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
