"""Train a one-class YOLO11 detector using the prepared train/valid splits."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is importable when executed as: python scripts/<name>.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import YOLO_MODEL_DIR


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/yolo_detection/data.yaml")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default=None, help="Contoh: 0 untuk GPU NVIDIA, cpu untuk CPU")
    parser.add_argument("--workers", type=int, default=0, help="Default 0 untuk kompatibilitas Windows")
    args = parser.parse_args()
    if args.epochs < 1 or args.image_size < 32 or args.batch < 1 or args.workers < 0:
        parser.error("epochs, image-size, batch harus positif dan workers tidak boleh negatif")
    data_path = Path(args.data).resolve()
    if not data_path.is_file():
        print(f"ERROR: file dataset YAML tidak ditemukan: {data_path}", file=sys.stderr)
        return 1
    try:
        from ultralytics import YOLO
        model = YOLO(args.weights)
        kwargs = {
            "data": str(data_path), "epochs": args.epochs,
            "imgsz": args.image_size, "batch": args.batch,
            "workers": args.workers, "project": str(YOLO_MODEL_DIR),
            "name": "rupiah_yolo11n", "exist_ok": True,
            "pretrained": True, "patience": 15, "verbose": True,
        }
        if args.device is not None:
            kwargs["device"] = args.device
        model.train(**kwargs)
    except Exception as exc:
        print(f"ERROR: training YOLO11 gagal: {exc}", file=sys.stderr)
        return 1
    best = YOLO_MODEL_DIR / "rupiah_yolo11n" / "weights" / "best.pt"
    if not best.is_file():
        print(f"ERROR: training selesai tetapi checkpoint best.pt tidak ditemukan: {best}", file=sys.stderr)
        return 1
    print(f"Checkpoint detector tersimpan: {best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
