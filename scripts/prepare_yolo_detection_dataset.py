"""Prepare class-agnostic YOLO detector data from data/splits."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is importable when executed as: python scripts/<name>.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.yolo_detection_dataset import (
    YOLODatasetBuildError,
    build_class_agnostic_dataset,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/splits")
    parser.add_argument("--output", default="data/yolo_detection")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        output = build_class_agnostic_dataset(args.source, args.output, overwrite=args.overwrite)
    except (YOLODatasetBuildError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Dataset YOLO class-agnostic siap: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
