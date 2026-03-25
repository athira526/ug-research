from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_layer import export_trashnet_from_hf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the Hugging Face TrashNet dataset into folder-per-class format."
    )
    parser.add_argument(
        "--dataset-id",
        type=str,
        default="garythung/trashnet",
        help="Hugging Face dataset id.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to export.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write the folder-structured export into.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = export_trashnet_from_hf(
        output_dir=args.output_dir,
        dataset_id=args.dataset_id,
        split=args.split,
    )
    print(f"Exported TrashNet to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
