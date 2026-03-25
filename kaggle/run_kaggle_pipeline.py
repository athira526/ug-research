from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kaggle helper that runs preprocessing/training and bundles the outputs."
    )
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--trashnet-dir", type=Path, default=None)
    parser.add_argument(
        "--trashnet-hf-dataset",
        type=str,
        default="garythung/trashnet",
        help="Optional Hugging Face TrashNet dataset id used when --trashnet-dir is omitted or empty.",
    )
    parser.add_argument(
        "--trashnet-hf-split",
        type=str,
        default="train",
        help="Hugging Face TrashNet split to export when using direct code loading.",
    )
    parser.add_argument("--taco-dir", type=Path, required=True)
    parser.add_argument("--default-unmapped-label", type=str, default="trash")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--det-image-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--det-batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yolov8n", "yolov8m", "mobilenet_v3", "efficientdet_d0"],
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["trashnet_to_taco", "taco_to_trashnet", "combined_to_taco"],
    )
    parser.add_argument("--bundle-name", type=str, default="ug_research_results_bundle")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    runner_script = project_root / "scripts" / "run_comparative_experiments.py"
    if not runner_script.exists():
        raise FileNotFoundError(f"Could not find runner script at {runner_script}")

    cmd = [
        sys.executable,
        str(runner_script),
        "--project-root",
        str(project_root),
        "--taco-dir",
        str(args.taco_dir.resolve()),
        "--trashnet-hf-dataset",
        args.trashnet_hf_dataset,
        "--trashnet-hf-split",
        args.trashnet_hf_split,
        "--default-unmapped-label",
        args.default_unmapped_label,
        "--epochs",
        str(args.epochs),
        "--image-size",
        str(args.image_size),
        "--det-image-size",
        str(args.det_image_size),
        "--batch-size",
        str(args.batch_size),
        "--det-batch-size",
        str(args.det_batch_size),
        "--device",
        str(args.device),
        "--models",
        *args.models,
        "--scenarios",
        *args.scenarios,
    ]
    if args.trashnet_dir is not None:
        cmd.extend(["--trashnet-dir", str(args.trashnet_dir.resolve())])

    subprocess.run(cmd, cwd=project_root, check=True)

    bundle_root = project_root / args.bundle_name
    if bundle_root.exists():
        shutil.rmtree(bundle_root)
    bundle_root.mkdir(parents=True, exist_ok=True)

    for relative_path in ["results", "data/processed", "README.md", "requirements.txt"]:
        source = project_root / relative_path
        if not source.exists():
            continue
        destination = bundle_root / relative_path
        if source.is_dir():
            shutil.copytree(source, destination)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)

    run_config = {
        "project_root": str(project_root),
        "trashnet_dir": str(args.trashnet_dir.resolve()) if args.trashnet_dir else None,
        "trashnet_hf_dataset": args.trashnet_hf_dataset,
        "trashnet_hf_split": args.trashnet_hf_split,
        "taco_dir": str(args.taco_dir.resolve()),
        "default_unmapped_label": args.default_unmapped_label,
        "epochs": args.epochs,
        "image_size": args.image_size,
        "det_image_size": args.det_image_size,
        "batch_size": args.batch_size,
        "det_batch_size": args.det_batch_size,
        "device": args.device,
        "models": args.models,
        "scenarios": args.scenarios,
    }
    (bundle_root / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    archive_path = shutil.make_archive(str(bundle_root), "zip", root_dir=bundle_root)
    print(json.dumps({"bundle_root": str(bundle_root), "archive_path": archive_path}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
