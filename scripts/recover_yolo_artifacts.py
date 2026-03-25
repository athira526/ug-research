from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training import recover_yolo_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recover YOLO metrics and prediction CSVs from an existing best.pt checkpoint."
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--scenario-name", type=str, required=True)
    parser.add_argument("--model-key", type=str, choices=["yolov8n", "yolov8m"], required=True)
    parser.add_argument("--data-yaml-path", type=Path, required=True)
    parser.add_argument("--best-model-path", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--skip-predictions", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = recover_yolo_experiment(
        project_root=args.project_root,
        scenario_name=args.scenario_name,
        model_key=args.model_key,
        data_yaml_path=args.data_yaml_path,
        best_model_path=args.best_model_path,
        image_size=args.image_size,
        batch_size=args.batch_size,
        workers=args.workers,
        device=args.device,
        export_predictions=not args.skip_predictions,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
