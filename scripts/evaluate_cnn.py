"""Evaluate the trained ResNet18 checkpoint on the untouched test split."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from config.class_labels import YOLO_CLASS_TO_NOMINAL
from config.settings import SPLITS_DIR, RESNET18_MODEL_DIR
from src.classification.resnet18_trainer import load_resnet18_checkpoint
from src.pipeline.cnn_dataset_builder import build_cnn_dataset


def main() -> int:
    try:
        checkpoint_path = RESNET18_MODEL_DIR / "rupiah_resnet18.pth"
        model, metadata = load_resnet18_checkpoint(
            checkpoint_path,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        device = next(model.parameters()).device
        test_result = build_cnn_dataset(
            SPLITS_DIR / "test",
            training=False,
            undersample_dominant=False,
            input_size=int(metadata["input_size"]),
        )
        loader = DataLoader(test_result.dataset, batch_size=16, shuffle=False, num_workers=0)
        labels: list[int] = []
        predictions: list[int] = []
        model.eval()
        with torch.no_grad():
            for images, targets in loader:
                logits = model(images.to(device))
                predictions.extend(torch.argmax(logits, dim=1).cpu().tolist())
                labels.extend(targets.tolist())

        y_true = np.asarray(labels, dtype=np.int64)
        y_pred = np.asarray(predictions, dtype=np.int64)
        class_ids = sorted(YOLO_CLASS_TO_NOMINAL)
        accuracy = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, labels=class_ids, average="macro", zero_division=0))
        balanced = float(balanced_accuracy_score(y_true, y_pred))
        print("\nHASIL EVALUASI TEST RESNET18")
        print(f"Test ROI              : {len(y_true)}")
        print(f"Accuracy              : {accuracy:.4%}")
        print(f"Macro F1              : {macro_f1:.4%}")
        print(f"Balanced accuracy     : {balanced:.4%}")
        print("\nClassification report:")
        print(classification_report(
            y_true, y_pred, labels=class_ids,
            target_names=[f"Rp{YOLO_CLASS_TO_NOMINAL[i]:,}".replace(",", ".") for i in class_ids],
            zero_division=0,
        ))
        print("Target accuracy >=90%:", accuracy >= 0.90)
        print("Target macro F1 >=90%:", macro_f1 >= 0.90)
        print(
            "Catatan: metrik ini mengukur klasifikasi pada ROI ground-truth. "
            "Ini bukan evaluasi deteksi OpenCV atau akurasi nominal end-to-end."
        )
        return 0
    except Exception as exc:
        print(f"Evaluasi CNN gagal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
