from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_layer import prepare_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare TrashNet + TACO data for unified 6-class experiments."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Project root that contains the data/ directory.",
    )
    parser.add_argument(
        "--trashnet-dir",
        type=Path,
        default=None,
        help="Optional override for the raw TrashNet directory.",
    )
    parser.add_argument(
        "--trashnet-hf-dataset",
        type=str,
        default="garythung/trashnet",
        help="Optional Hugging Face TrashNet dataset id used when the local TrashNet directory is empty.",
    )
    parser.add_argument(
        "--trashnet-hf-split",
        type=str,
        default="train",
        help="Hugging Face TrashNet split to export when using direct code loading.",
    )
    parser.add_argument(
        "--taco-dir",
        type=Path,
        default=None,
        help="Optional override for the raw TACO directory.",
    )
    parser.add_argument(
        "--default-unmapped-label",
        type=str,
        default=None,
        help="Optional fallback class for unmapped TACO labels, for example 'trash'.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    outputs = prepare_data(
        project_root=args.project_root,
        trashnet_dir=args.trashnet_dir,
        taco_dir=args.taco_dir,
        default_unmapped_label=args.default_unmapped_label,
        trashnet_hf_dataset=args.trashnet_hf_dataset,
        trashnet_hf_split=args.trashnet_hf_split,
    )

    print("Prepared data manifests:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")

    summary_path = outputs["summary"]
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    print("\nPreparation summary:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
