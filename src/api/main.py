from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.app_core import ensure_runtime_paths, read_json
from src.blockchain_layer import WasteLedgerService
from src.metadata_layer import generate_waste_metadata, summarize_metadata
from src.route_optimization_layer import plan_routes
from src.routing_layer import run_confidence_routing, summarize_routing

app = FastAPI(title="UG Research Waste Management API", version="0.1.0")


class ApiModel(BaseModel):
    model_config = {"protected_namespaces": ()}


class ExperimentRequest(ApiModel):
    project_root: str
    trashnet_dir: str
    taco_dir: str
    default_unmapped_label: str = "trash"
    epochs: int = 10
    image_size: int = 224
    det_image_size: int = 640
    batch_size: int = 32
    det_batch_size: int = 16
    device: Optional[str] = None
    models: list[str] = Field(default_factory=lambda: ["yolov8n", "yolov8m", "efficientdet_d0", "mobilenet_v3"])
    scenarios: list[str] = Field(default_factory=lambda: ["trashnet_to_taco", "taco_to_trashnet", "combined_to_taco"])


class MetadataRequest(ApiModel):
    project_root: str
    prediction_csv: str
    model_name: str
    scenario_name: str
    location_map_csv: Optional[str] = None


class RoutingRequest(ApiModel):
    project_root: str
    metadata_csv: str
    high_threshold: float = 0.85
    medium_threshold: float = 0.50
    ledger_backend: str = "local"


class RoutePlanRequest(ApiModel):
    project_root: str
    routed_metadata_csv: str
    vehicle_count: int = 3
    vehicle_capacity_kg: float = 25.0
    depot_latitude: float = 12.9716
    depot_longitude: float = 77.5946
    osrm_base_url: Optional[str] = None
    ledger_backend: str = "local"


class PipelineRequest(ApiModel):
    project_root: str
    prediction_csv: str
    model_name: str
    scenario_name: str
    location_map_csv: Optional[str] = None
    high_threshold: float = 0.85
    medium_threshold: float = 0.50
    vehicle_count: int = 3
    vehicle_capacity_kg: float = 25.0
    depot_latitude: float = 12.9716
    depot_longitude: float = 77.5946
    osrm_base_url: Optional[str] = None
    ledger_backend: str = "local"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/experiments/run")
def run_experiments(request: ExperimentRequest) -> dict:
    project_root = Path(request.project_root).resolve()
    script_path = project_root / "scripts" / "run_comparative_experiments.py"
    if not script_path.exists():
        raise HTTPException(status_code=404, detail=f"Experiment runner not found at {script_path}")

    cmd = [
        sys.executable,
        str(script_path),
        "--project-root", str(project_root),
        "--trashnet-dir", str(Path(request.trashnet_dir).resolve()),
        "--taco-dir", str(Path(request.taco_dir).resolve()),
        "--default-unmapped-label", request.default_unmapped_label,
        "--epochs", str(request.epochs),
        "--image-size", str(request.image_size),
        "--det-image-size", str(request.det_image_size),
        "--batch-size", str(request.batch_size),
        "--det-batch-size", str(request.det_batch_size),
        "--models", *request.models,
        "--scenarios", *request.scenarios,
    ]
    if request.device is not None:
        cmd.extend(["--device", request.device])

    subprocess.run(cmd, cwd=project_root, check=True)
    return {
        "status": "completed",
        "report_csv": str((project_root / "results" / "reports" / "comparative_results.csv").resolve()),
        "report_markdown": str((project_root / "results" / "reports" / "comparative_report.md").resolve()),
    }


@app.post("/metadata/generate")
def metadata_generate(request: MetadataRequest) -> dict:
    return generate_waste_metadata(
        project_root=request.project_root,
        prediction_csv=request.prediction_csv,
        model_name=request.model_name,
        scenario_name=request.scenario_name,
        location_map_csv=request.location_map_csv,
    )


@app.get("/metadata/summary")
def metadata_summary(project_root: str) -> dict:
    runtime_paths = ensure_runtime_paths(project_root)
    metadata_files = sorted(runtime_paths.metadata_dir.glob("*_summary.json"))
    if not metadata_files:
        return {"available": False}
    latest = metadata_files[-1]
    return {"available": True, "summary_path": str(latest.resolve()), "summary": read_json(latest, {})}


@app.post("/routing/run")
def routing_run(request: RoutingRequest) -> dict:
    return run_confidence_routing(
        project_root=request.project_root,
        metadata_csv=request.metadata_csv,
        high_threshold=request.high_threshold,
        medium_threshold=request.medium_threshold,
        ledger_backend=request.ledger_backend,
    )


@app.get("/routing/summary")
def routing_summary(project_root: str) -> dict:
    runtime_paths = ensure_runtime_paths(project_root)
    routed_path = runtime_paths.queues_dir / "routed_metadata.csv"
    if not routed_path.exists():
        return {"available": False}
    return {"available": True, "summary": summarize_routing(pd.read_csv(routed_path))}


@app.post("/routes/plan")
def route_plan(request: RoutePlanRequest) -> dict:
    return plan_routes(
        project_root=request.project_root,
        routed_metadata_csv=request.routed_metadata_csv,
        vehicle_count=request.vehicle_count,
        vehicle_capacity_kg=request.vehicle_capacity_kg,
        depot_latitude=request.depot_latitude,
        depot_longitude=request.depot_longitude,
        osrm_base_url=request.osrm_base_url,
        ledger_backend=request.ledger_backend,
    )


@app.get("/ledger/events")
def ledger_events(project_root: str, backend: str = "local") -> dict:
    ledger = WasteLedgerService(project_root, backend=backend)
    return {
        "stats": ledger.stats(),
        "events": ledger.list_events(),
    }


@app.post("/pipeline/run")
def pipeline_run(request: PipelineRequest) -> dict:
    metadata_outputs = generate_waste_metadata(
        project_root=request.project_root,
        prediction_csv=request.prediction_csv,
        model_name=request.model_name,
        scenario_name=request.scenario_name,
        location_map_csv=request.location_map_csv,
    )
    routing_outputs = run_confidence_routing(
        project_root=request.project_root,
        metadata_csv=metadata_outputs["metadata_csv"],
        high_threshold=request.high_threshold,
        medium_threshold=request.medium_threshold,
        ledger_backend=request.ledger_backend,
    )
    route_outputs = plan_routes(
        project_root=request.project_root,
        routed_metadata_csv=routing_outputs["routed_metadata_csv"],
        vehicle_count=request.vehicle_count,
        vehicle_capacity_kg=request.vehicle_capacity_kg,
        depot_latitude=request.depot_latitude,
        depot_longitude=request.depot_longitude,
        osrm_base_url=request.osrm_base_url,
        ledger_backend=request.ledger_backend,
    )
    return {
        "metadata": metadata_outputs,
        "routing": routing_outputs,
        "routes": route_outputs,
    }
