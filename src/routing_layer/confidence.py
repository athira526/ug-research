from __future__ import annotations

from pathlib import Path
import json

import pandas as pd

from src.app_core import ensure_runtime_paths
from src.blockchain_layer import WasteLedgerService


def _confidence_band(confidence: float, high_threshold: float, medium_threshold: float) -> str:
    if confidence >= high_threshold:
        return "high"
    if confidence >= medium_threshold:
        return "medium"
    return "low"


def run_confidence_routing(
    project_root: str | Path,
    metadata_csv: str | Path,
    high_threshold: float = 0.85,
    medium_threshold: float = 0.50,
    ledger_backend: str = "local",
) -> dict[str, str]:
    runtime_paths = ensure_runtime_paths(project_root)
    ledger = WasteLedgerService(project_root, backend=ledger_backend)
    df = pd.read_csv(metadata_csv)
    if df.empty:
        raise ValueError(f"No metadata rows found in {metadata_csv}")

    routed = df.copy()
    routed["confidence_band"] = routed["confidence"].apply(
        lambda score: _confidence_band(float(score), high_threshold, medium_threshold)
    )
    routed["routing_decision"] = routed["confidence_band"].map(
        {
            "high": "direct_blockchain_commit",
            "medium": "pending_queue",
            "low": "human_review_queue",
        }
    )
    routed["confirmed_for_routing"] = routed["confidence_band"] == "high"

    high_df = routed[routed["routing_decision"] == "direct_blockchain_commit"].copy()
    medium_df = routed[routed["routing_decision"] == "pending_queue"].copy()
    low_df = routed[routed["routing_decision"] == "human_review_queue"].copy()

    high_path = runtime_paths.queues_dir / "direct_commit.csv"
    pending_path = runtime_paths.queues_dir / "pending_queue.csv"
    review_path = runtime_paths.queues_dir / "human_review_queue.csv"
    routed_path = runtime_paths.queues_dir / "routed_metadata.csv"

    high_df.to_csv(high_path, index=False)
    medium_df.to_csv(pending_path, index=False)
    low_df.to_csv(review_path, index=False)
    routed.to_csv(routed_path, index=False)

    for record in high_df.to_dict(orient="records"):
        ledger.log_detection(record)

    summary = summarize_routing(routed)
    summary_path = runtime_paths.queues_dir / "routing_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "routed_metadata_csv": str(routed_path.resolve()),
        "direct_commit_csv": str(high_path.resolve()),
        "pending_queue_csv": str(pending_path.resolve()),
        "human_review_queue_csv": str(review_path.resolve()),
        "summary_json": str(summary_path.resolve()),
    }


def summarize_routing(routed: str | Path | pd.DataFrame) -> dict:
    if isinstance(routed, pd.DataFrame):
        df = routed.copy()
    else:
        df = pd.read_csv(routed)

    if df.empty:
        return {
            "num_records": 0,
            "decision_counts": {},
            "high_confidence_ratio": 0.0,
        }

    return {
        "num_records": int(len(df)),
        "decision_counts": {
            str(label): int(count)
            for label, count in df["routing_decision"].value_counts().sort_index().items()
        },
        "high_confidence_ratio": float((df["routing_decision"] == "direct_blockchain_commit").mean()),
        "average_confidence": float(df["confidence"].mean()),
    }
