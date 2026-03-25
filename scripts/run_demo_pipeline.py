from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app_core import ensure_runtime_paths, read_json
from src.blockchain_layer import WasteLedgerService
from src.metadata_layer import generate_waste_metadata
from src.route_optimization_layer import plan_routes
from src.routing_layer import run_confidence_routing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the end-to-end demo pipeline from a saved detector prediction CSV."
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--prediction-csv",
        type=Path,
        default=PROJECT_ROOT / "results" / "predictions" / "trashnet_to_taco" / "yolov8n_predictions.csv",
    )
    parser.add_argument("--model-name", type=str, default="yolov8n")
    parser.add_argument("--scenario-name", type=str, default="trashnet_to_taco")
    parser.add_argument("--confidence-threshold", type=float, default=0.50)
    parser.add_argument("--high-threshold", type=float, default=0.85)
    parser.add_argument("--medium-threshold", type=float, default=0.50)
    parser.add_argument("--vehicle-count", type=int, default=3)
    parser.add_argument("--vehicle-capacity-kg", type=float, default=25.0)
    parser.add_argument("--depot-latitude", type=float, default=12.9716)
    parser.add_argument("--depot-longitude", type=float, default=77.5946)
    parser.add_argument("--osrm-base-url", type=str, default=None)
    return parser.parse_args()


def _threshold_suffix(confidence_threshold: float) -> str:
    threshold_key = int(round(float(confidence_threshold) * 100))
    return f"conf{threshold_key:02d}"


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    runtime_paths = ensure_runtime_paths(project_root)
    report_dir = project_root / "results" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(args.prediction_csv)
    if predictions.empty:
        raise ValueError(f"No predictions were found in {args.prediction_csv}")

    filtered = predictions[predictions["confidence"] >= float(args.confidence_threshold)].copy()
    if filtered.empty:
        raise ValueError(
            f"No predictions remain after filtering at confidence >= {args.confidence_threshold:.2f}"
        )

    suffix = _threshold_suffix(args.confidence_threshold)
    filtered_name = f"{args.model_name}_predictions_{suffix}.csv"
    filtered_prediction_path = args.prediction_csv.resolve().parent / filtered_name
    filtered.to_csv(filtered_prediction_path, index=False)

    ledger = WasteLedgerService(project_root, backend="local")
    ledger_before = ledger.stats()

    demo_model_name = f"{args.model_name}_{suffix}"
    metadata_outputs = generate_waste_metadata(
        project_root=project_root,
        prediction_csv=filtered_prediction_path,
        model_name=demo_model_name,
        scenario_name=args.scenario_name,
        output_name=f"{args.scenario_name}_{demo_model_name}_metadata",
    )
    routing_outputs = run_confidence_routing(
        project_root=project_root,
        metadata_csv=metadata_outputs["metadata_csv"],
        high_threshold=args.high_threshold,
        medium_threshold=args.medium_threshold,
        ledger_backend="local",
    )
    route_outputs = plan_routes(
        project_root=project_root,
        routed_metadata_csv=routing_outputs["routed_metadata_csv"],
        vehicle_count=args.vehicle_count,
        vehicle_capacity_kg=args.vehicle_capacity_kg,
        depot_latitude=args.depot_latitude,
        depot_longitude=args.depot_longitude,
        osrm_base_url=args.osrm_base_url,
        ledger_backend="local",
    )
    ledger_after = ledger.stats()

    summary = {
        "input_prediction_csv": str(Path(args.prediction_csv).resolve()),
        "filtered_prediction_csv": str(filtered_prediction_path.resolve()),
        "model_name": args.model_name,
        "scenario_name": args.scenario_name,
        "confidence_threshold": float(args.confidence_threshold),
        "filtered_prediction_summary": {
            "num_rows": int(len(filtered)),
            "num_images": int(filtered["image_path"].nunique()) if "image_path" in filtered.columns else 0,
            "average_confidence": float(filtered["confidence"].mean()),
            "max_confidence": float(filtered["confidence"].max()),
        },
        "metadata_outputs": metadata_outputs,
        "metadata_summary": read_json(metadata_outputs["summary_json"], {}),
        "routing_outputs": routing_outputs,
        "routing_summary": read_json(routing_outputs["summary_json"], {}),
        "route_outputs": route_outputs,
        "route_summary": read_json(route_outputs["route_summary_json"], {}),
        "ledger_before": ledger_before,
        "ledger_after": ledger_after,
        "ledger_events_added": int(ledger_after.get("num_events", 0) - ledger_before.get("num_events", 0)),
        "runtime_paths": {
            "metadata_dir": str(runtime_paths.metadata_dir.resolve()),
            "queues_dir": str(runtime_paths.queues_dir.resolve()),
            "routes_dir": str(runtime_paths.routes_dir.resolve()),
            "ledger_dir": str(runtime_paths.ledger_dir.resolve()),
        },
    }

    summary_path = report_dir / "demo_pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
