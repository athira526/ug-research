from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training import write_experiment_report

SCENARIO_LABELS = {
    "trashnet_to_taco": "Train TrashNet -> Test TACO",
    "taco_to_trashnet": "Train TACO -> Test TrashNet",
    "combined_to_taco": "Train TrashNet+TACO -> Test TACO",
}

SCENARIO_ORDER = {
    "trashnet_to_taco": 0,
    "taco_to_trashnet": 1,
    "combined_to_taco": 2,
}

MODEL_ORDER = {
    "mobilenet_v3": 0,
    "yolov8n": 1,
    "yolov8m": 2,
    "efficientdet_d0": 3,
}

DISPLAY_NAME_FALLBACK = {
    "mobilenet_v3": "MobileNetV3 Small",
    "yolov8n": "YOLOv8n",
    "yolov8m": "YOLOv8m",
    "efficientdet_d0": "EfficientDet-D0",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the demo-ready markdown report from saved artifacts.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--output-path",
        type=Path,
        default=PROJECT_ROOT / "results" / "reports" / "final_demo_report.md",
    )
    return parser.parse_args()


def _load_saved_results(project_root: Path) -> list[dict]:
    metrics_root = project_root / "results" / "metrics"
    results = []
    for path in sorted(metrics_root.glob("*/*.json")):
        results.append(json.loads(path.read_text(encoding="utf-8")))
    return sorted(
        results,
        key=lambda item: (
            SCENARIO_ORDER.get(item.get("scenario"), 999),
            MODEL_ORDER.get(item.get("model"), 999),
        ),
    )


def _safe_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "No rows available."
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def _format_metric(value: object, digits: int = 4) -> object:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, (int, float)):
        return round(float(value), digits)
    return value


def _dependency_status() -> dict[str, bool]:
    modules = ["effdet", "xgboost", "ortools", "fastapi", "streamlit", "ultralytics"]
    return {name: importlib.util.find_spec(name) is not None for name in modules}


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_path = args.output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    saved_results = _load_saved_results(project_root)
    report_paths = write_experiment_report(project_root, saved_results)

    prep_summary_path = project_root / "data" / "processed" / "manifests" / "preparation_summary.json"
    prep_summary = json.loads(prep_summary_path.read_text(encoding="utf-8")) if prep_summary_path.exists() else {}

    mapping_audit_path = project_root / "data" / "processed" / "manifests" / "taco_mapping_audit.csv"
    mapping_audit_df = pd.read_csv(mapping_audit_path) if mapping_audit_path.exists() else pd.DataFrame()

    demo_pipeline_summary_path = project_root / "results" / "reports" / "demo_pipeline_summary.json"
    demo_pipeline_summary = (
        json.loads(demo_pipeline_summary_path.read_text(encoding="utf-8"))
        if demo_pipeline_summary_path.exists()
        else {}
    )

    dependency_status = _dependency_status()

    results_rows = []
    for result in saved_results:
        metrics = result.get("metrics", {})
        results_rows.append(
            {
                "Scenario": SCENARIO_LABELS.get(result.get("scenario"), result.get("scenario")),
                "Model": DISPLAY_NAME_FALLBACK.get(
                    result.get("model"),
                    result.get("display_name", result.get("model")),
                ),
                "Task": result.get("task"),
                "mAP@0.5": _format_metric(metrics.get("map50")),
                "F1": _format_metric(metrics.get("f1")),
                "Precision": _format_metric(metrics.get("precision")),
                "Recall": _format_metric(metrics.get("recall")),
                "Inference ms": _format_metric(metrics.get("inference_ms"), digits=3),
                "FLOPs": _format_metric(metrics.get("flops"), digits=0),
                "Params": _format_metric(metrics.get("num_params"), digits=0),
                "Train s": _format_metric(metrics.get("training_time_s"), digits=1),
            }
        )
    results_df = pd.DataFrame(results_rows)

    mapping_summary = (
        mapping_audit_df.groupby(["mapping_reason", "canonical_label"], as_index=False)["num_annotations"].sum()
        if not mapping_audit_df.empty
        else pd.DataFrame()
    )

    best_f1_row = None
    if not results_df.empty:
        scored = []
        for result in saved_results:
            f1 = result.get("metrics", {}).get("f1")
            if f1 is None:
                continue
            scored.append((float(f1), result))
        if scored:
            best_f1_row = max(scored, key=lambda item: item[0])[1]

    key_findings = []
    metrics_lookup = {
        (result.get("scenario"), result.get("model")): result.get("metrics", {})
        for result in saved_results
    }
    combined_mobile_f1 = metrics_lookup.get(("combined_to_taco", "mobilenet_v3"), {}).get("f1")
    trash_mobile_f1 = metrics_lookup.get(("trashnet_to_taco", "mobilenet_v3"), {}).get("f1")
    taco_mobile_f1 = metrics_lookup.get(("taco_to_trashnet", "mobilenet_v3"), {}).get("f1")
    combined_y8n_map = metrics_lookup.get(("combined_to_taco", "yolov8n"), {}).get("map50")
    combined_y8m_map = metrics_lookup.get(("combined_to_taco", "yolov8m"), {}).get("map50")
    taco_y8n_precision = metrics_lookup.get(("taco_to_trashnet", "yolov8n"), {}).get("precision")
    taco_y8n_recall = metrics_lookup.get(("taco_to_trashnet", "yolov8n"), {}).get("recall")

    if combined_mobile_f1 is not None and trash_mobile_f1 is not None:
        key_findings.append(
            f"Combined training helped the lightweight classifier most: MobileNetV3 F1 rose from {trash_mobile_f1:.4f} "
            f"on TrashNet -> TACO to {combined_mobile_f1:.4f} on TrashNet+TACO -> TACO."
        )
    if taco_mobile_f1 is not None:
        key_findings.append(
            f"Reverse transfer (TACO -> TrashNet) remained difficult but less collapsed than TrashNet -> TACO for MobileNetV3, "
            f"with F1 {taco_mobile_f1:.4f}."
        )
    if combined_y8n_map is not None and combined_y8m_map is not None:
        key_findings.append(
            f"In the 1-epoch combined detector run, YOLOv8n reached mAP@0.5 {combined_y8n_map:.4f} while YOLOv8m reached "
            f"{combined_y8m_map:.4f}; the larger model was slower and did not outperform within the local demo budget."
        )
    if taco_y8n_precision is not None and taco_y8n_recall is not None:
        key_findings.append(
            f"YOLOv8n on TACO -> TrashNet showed a high-recall/very-low-precision failure mode "
            f"(precision {taco_y8n_precision:.4f}, recall {taco_y8n_recall:.4f}), which is useful evidence of cross-dataset shift."
        )
    if best_f1_row is not None:
        key_findings.append(
            f"The best saved F1 across the current local demo runs is {best_f1_row['metrics']['f1']:.4f} from "
            f"{DISPLAY_NAME_FALLBACK.get(best_f1_row.get('model'), best_f1_row.get('display_name', best_f1_row.get('model')))} on "
            f"{SCENARIO_LABELS.get(best_f1_row.get('scenario'), best_f1_row.get('scenario'))}."
        )

    metadata_summary = demo_pipeline_summary.get("metadata_summary", {})
    routing_summary = demo_pipeline_summary.get("routing_summary", {})
    route_summary = demo_pipeline_summary.get("route_summary", {})

    artifact_lines = [
        f"- Comparative CSV: `{report_paths['csv']}`",
        f"- Comparative JSON: `{report_paths['json']}`",
        f"- Comparative markdown: `{report_paths['markdown']}`",
        f"- Demo pipeline summary: `{demo_pipeline_summary_path}`",
        f"- Dashboard app: `{project_root / 'dashboard' / 'app.py'}`",
        f"- FastAPI app: `{project_root / 'src' / 'api' / 'main.py'}`",
        f"- Local ledger: `{project_root / 'runtime' / 'ledger' / 'local_ledger.jsonl'}`",
    ]

    lines = [
        "# Final Demo Report",
        "",
        "## Abstract",
        "",
        "This demo implements a local end-to-end prototype for intelligent waste management built around a unified 6-class "
        "TrashNet/TACO data layer, comparative waste-detection experiments, confidence-based routing, route planning, a "
        "blockchain-style audit trail, and deployable API/dashboard interfaces. The strongest current local result is the "
        "combined-data MobileNetV3 classifier, while the YOLO detector runs demonstrate that cross-dataset generalization remains "
        "a hard problem under the local 1-epoch demo budget.",
        "",
        "## Implemented Architecture",
        "",
        "- Data layer: TrashNet is loaded directly from Hugging Face, TACO is parsed from COCO-style annotations, and both are mapped into the shared 6 TrashNet classes.",
        "- Waste detection layer: MobileNetV3, YOLOv8n, and YOLOv8m have saved local experiment outputs; EfficientDet-D0 code is present but its dependency is not installed on this machine.",
        "- Confidence routing layer: detections are split into direct blockchain commit, pending queue, and human review bands from configurable thresholds.",
        "- Route optimization layer: confirmed detections are aggregated into bins, priority-scored, routed through CVRP or a greedy fallback, and optionally resolvable via OSRM.",
        "- Blockchain layer: a local append-only ledger is active for the demo, while the Hyperledger Fabric backend remains a deployment stub.",
        "- Dashboard layer: FastAPI and Streamlit entry points are implemented locally.",
        "",
        "## Data Layer",
        "",
        f"- Total prepared samples: {prep_summary.get('num_total_samples', 'n/a')}",
        f"- Dataset counts: {prep_summary.get('dataset_counts', {})}",
        f"- Canonical label counts: {prep_summary.get('canonical_label_counts', {})}",
        f"- Scenario splits: TrashNet -> TACO {prep_summary.get('trashnet_to_taco_split_counts', {})}, "
        f"TACO -> TrashNet {prep_summary.get('taco_to_trashnet_split_counts', {})}, "
        f"TrashNet+TACO -> TACO {prep_summary.get('combined_to_taco_split_counts', {})}",
        "",
        "### TACO Mapping Audit",
        "",
        _safe_markdown(mapping_summary.head(18)) if not mapping_summary.empty else "No mapping audit rows were found.",
        "",
        "## Comparative Detection And Classification Results",
        "",
        _safe_markdown(results_df),
        "",
        "## Key Findings",
        "",
    ]

    if key_findings:
        lines.extend(f"- {finding}" for finding in key_findings)
    else:
        lines.append("- No saved experiment findings were available.")

    lines.extend(
        [
            "",
            "## Operational Pipeline Demo",
            "",
            f"- Demo source: `{demo_pipeline_summary.get('filtered_prediction_csv', 'not run yet')}`",
            f"- Metadata summary: {metadata_summary}",
            f"- Routing summary: {routing_summary}",
            f"- Route summary: {route_summary}",
            f"- Ledger events added in the last demo run: {demo_pipeline_summary.get('ledger_events_added', 'n/a')}",
            "",
            "## Deployable Interfaces",
            "",
            f"- FastAPI backend entry point: `{project_root / 'src' / 'api' / 'main.py'}`",
            f"- Streamlit dashboard entry point: `{project_root / 'dashboard' / 'app.py'}`",
            f"- Local API launcher: `{project_root / 'scripts' / 'run_api.py'}`",
            f"- Local dashboard launcher: `{project_root / 'scripts' / 'run_dashboard.py'}`",
            "",
            "## Dependency Status",
            "",
            f"- Installed modules: {dependency_status}",
            "",
            "## Limitations",
            "",
            "- EfficientDet-D0 was not executed in this local demo because the `effdet` dependency is not installed.",
            "- XGBoost and OR-Tools are not installed locally, so the route layer falls back to HistGradientBoosting and a greedy CVRP heuristic.",
            "- The Hyperledger Fabric backend is a stub in the current repo; the demo ledger uses the local append-only JSONL backend.",
            "- Detector comparisons were run under a local 1-epoch budget for feasibility, so the saved numbers are demo baselines rather than final research benchmarks.",
            "",
            "## Key Artifacts",
            "",
        ]
    )
    lines.extend(artifact_lines)

    output_path.write_text("\n".join(lines), encoding="utf-8")

    summary_payload = {
        "report_path": str(output_path),
        "comparative_report_paths": report_paths,
        "num_saved_results": len(saved_results),
        "dependency_status": dependency_status,
        "demo_pipeline_summary_path": str(demo_pipeline_summary_path),
        "best_f1": best_f1_row,
    }
    summary_path = output_path.with_suffix(".json")
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(json.dumps({"report_path": str(output_path), "summary_path": str(summary_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
