from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metadata_layer import generate_waste_metadata
from src.route_optimization_layer import plan_routes
from src.routing_layer import run_confidence_routing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local waste metadata -> routing -> route planning pipeline.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--prediction-csv", type=Path, required=True)
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--scenario-name", type=str, required=True)
    parser.add_argument("--location-map-csv", type=Path, default=None)
    parser.add_argument("--high-threshold", type=float, default=0.85)
    parser.add_argument("--medium-threshold", type=float, default=0.50)
    parser.add_argument("--vehicle-count", type=int, default=3)
    parser.add_argument("--vehicle-capacity-kg", type=float, default=25.0)
    parser.add_argument("--depot-latitude", type=float, default=12.9716)
    parser.add_argument("--depot-longitude", type=float, default=77.5946)
    parser.add_argument("--osrm-base-url", type=str, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metadata_outputs = generate_waste_metadata(
        project_root=args.project_root,
        prediction_csv=args.prediction_csv,
        model_name=args.model_name,
        scenario_name=args.scenario_name,
        location_map_csv=args.location_map_csv,
    )
    routing_outputs = run_confidence_routing(
        project_root=args.project_root,
        metadata_csv=metadata_outputs["metadata_csv"],
        high_threshold=args.high_threshold,
        medium_threshold=args.medium_threshold,
    )
    route_outputs = plan_routes(
        project_root=args.project_root,
        routed_metadata_csv=routing_outputs["routed_metadata_csv"],
        vehicle_count=args.vehicle_count,
        vehicle_capacity_kg=args.vehicle_capacity_kg,
        depot_latitude=args.depot_latitude,
        depot_longitude=args.depot_longitude,
        osrm_base_url=args.osrm_base_url,
    )
    print(
        json.dumps(
            {
                "metadata": metadata_outputs,
                "routing": routing_outputs,
                "routes": route_outputs,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
