from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_layer import prepare_data, prepare_detection_data
from src.training import (
    MODEL_SPECS,
    SCENARIO_SPECS,
    run_efficientdet_experiment,
    run_mobilenet_experiment,
    run_yolo_experiment,
    write_experiment_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run comparative cross-dataset experiments for waste detection."
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--trashnet-dir", type=Path, default=None)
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
    parser.add_argument("--taco-dir", type=Path, default=None)
    parser.add_argument("--default-unmapped-label", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--det-image-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--det-batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(SCENARIO_SPECS.keys()),
        choices=list(SCENARIO_SPECS.keys()),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_SPECS.keys()),
        choices=list(MODEL_SPECS.keys()),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    classification_outputs = prepare_data(
        project_root=args.project_root,
        trashnet_dir=args.trashnet_dir,
        taco_dir=args.taco_dir,
        default_unmapped_label=args.default_unmapped_label,
        trashnet_hf_dataset=args.trashnet_hf_dataset,
        trashnet_hf_split=args.trashnet_hf_split,
    )
    detection_outputs = prepare_detection_data(
        project_root=args.project_root,
        trashnet_dir=args.trashnet_dir,
        taco_dir=args.taco_dir,
        default_unmapped_label=args.default_unmapped_label,
        trashnet_hf_dataset=args.trashnet_hf_dataset,
        trashnet_hf_split=args.trashnet_hf_split,
    )

    classifier_manifest_map = {
        "trashnet_to_taco": classification_outputs["trashnet_to_taco"],
        "taco_to_trashnet": classification_outputs["taco_to_trashnet"],
        "combined_to_taco": classification_outputs["combined_to_taco"],
    }
    detection_yaml_map = {
        "trashnet_to_taco": detection_outputs["trashnet_to_taco_data_yaml"],
        "taco_to_trashnet": detection_outputs["taco_to_trashnet_data_yaml"],
        "combined_to_taco": detection_outputs["combined_to_taco_data_yaml"],
    }
    detection_dir_map = {
        "trashnet_to_taco": detection_outputs["trashnet_to_taco_scenario_dir"],
        "taco_to_trashnet": detection_outputs["taco_to_trashnet_scenario_dir"],
        "combined_to_taco": detection_outputs["combined_to_taco_scenario_dir"],
    }

    results = []
    for scenario_name in args.scenarios:
        for model_name in args.models:
            model_spec = MODEL_SPECS[model_name]
            try:
                if model_spec["task"] == "classification":
                    results.append(
                        run_mobilenet_experiment(
                            project_root=args.project_root,
                            scenario_name=scenario_name,
                            manifest_path=classifier_manifest_map[scenario_name],
                            epochs=args.epochs,
                            batch_size=args.batch_size,
                            image_size=args.image_size,
                            device=args.device,
                        )
                    )
                elif model_name in {"yolov8n", "yolov8m"}:
                    results.append(
                        run_yolo_experiment(
                            project_root=args.project_root,
                            scenario_name=scenario_name,
                            model_key=model_name,
                            data_yaml_path=detection_yaml_map[scenario_name],
                            epochs=args.epochs,
                            image_size=args.det_image_size,
                            batch_size=args.det_batch_size,
                            device=args.device,
                        )
                    )
                elif model_name == "efficientdet_d0":
                    results.append(
                        run_efficientdet_experiment(
                            project_root=args.project_root,
                            scenario_name=scenario_name,
                            scenario_dir=detection_dir_map[scenario_name],
                            epochs=args.epochs,
                            image_size=args.det_image_size,
                            batch_size=args.det_batch_size,
                            device=args.device,
                        )
                    )
            except Exception as exc:
                results.append(
                    {
                        "status": "failed",
                        "task": model_spec["task"],
                        "scenario": scenario_name,
                        "model": model_name,
                        "display_name": model_spec["display_name"],
                        "metrics": {
                            "map50": None,
                            "f1": None,
                            "precision": None,
                            "recall": None,
                            "inference_ms": None,
                            "flops": None,
                            "num_params": None,
                            "training_time_s": None,
                        },
                        "artifacts": {},
                        "notes": [f"Run failed: {exc}"],
                    }
                )

    report_paths = write_experiment_report(args.project_root, results)
    print("Experiment report files:")
    for key, value in report_paths.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
