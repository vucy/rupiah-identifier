"""CLI for Stage 3 dataset preparation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_preparation import DatasetPreparationError, prepare_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Buat split dataset Rupiah 70:15:15 tanpa memecah source group."
    )
    parser.add_argument("--dataset-root", required=True, type=Path,
                        help="Folder hasil ekstraksi dataset (berisi train/valid/test/images dan labels).")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "splits")
    parser.add_argument("--manifest", type=Path,
                        default=PROJECT_ROOT / "data" / "manifests" / "split_manifest.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--restarts", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true",
                        help="Ganti output split dan manifest yang sudah ada.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        manifest = prepare_dataset(
            dataset_root=args.dataset_root,
            output_dir=args.output_dir,
            manifest_path=args.manifest,
            seed=args.seed,
            restarts=args.restarts,
            overwrite=args.overwrite,
        )
    except DatasetPreparationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # Defensive boundary for unexpected filesystem/runtime errors.
        print(f"ERROR tidak terduga: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3

    print(json.dumps({
        "total_images": manifest["total_images_after_deduplication"],
        "total_source_groups": manifest["total_source_groups"],
        "splits": manifest["splits"],
        "excluded_exact_duplicates": len(manifest["excluded_exact_duplicates"]),
        "manifest": str(args.manifest.resolve()),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
