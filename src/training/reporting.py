from __future__ import annotations

from pathlib import Path

import pandas as pd

from .common import ensure_results_layout, write_json


def write_experiment_report(project_root: str | Path, results: list[dict]) -> dict[str, str]:
    runtime_dirs = ensure_results_layout(project_root)
    rows = []
    for result in results:
        metrics = result.get("metrics", {})
        rows.append(
            {
                "scenario": result.get("scenario"),
                "model": result.get("model"),
                "status": result.get("status"),
                "task": result.get("task"),
                "map50": metrics.get("map50"),
                "f1": metrics.get("f1"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "inference_ms": metrics.get("inference_ms"),
                "flops": metrics.get("flops"),
                "num_params": metrics.get("num_params"),
                "training_time_s": metrics.get("training_time_s"),
                "notes": " | ".join(result.get("notes", [])),
            }
        )

    results_df = pd.DataFrame(rows)
    csv_path = runtime_dirs["reports_dir"] / "comparative_results.csv"
    json_path = runtime_dirs["reports_dir"] / "comparative_results.json"
    md_path = runtime_dirs["reports_dir"] / "comparative_report.md"
    results_df.to_csv(csv_path, index=False)
    write_json(results, json_path)

    try:
        summary_table = results_df.to_markdown(index=False) if not results_df.empty else "No experiment rows were produced."
    except Exception:
        summary_table = results_df.to_string(index=False) if not results_df.empty else "No experiment rows were produced."

    lines = [
        "# Comparative Experiment Report",
        "",
        "## Summary",
        "",
        summary_table,
        "",
        "## Notes",
        "",
        "- Detection exports and prediction files are structured to support a later waste metadata generation layer.",
        "- MobileNetV3 reports F1, precision, recall, inference time, FLOPs, and parameters. mAP@0.5 is marked not applicable because it is a classifier baseline.",
        "- EfficientDet-D0 uses the local custom trainer built around the effdet package and the exported COCO-style scenario splits.",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "csv": str(csv_path.resolve()),
        "json": str(json_path.resolve()),
        "markdown": str(md_path.resolve()),
    }
