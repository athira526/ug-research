from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from src.app_core import ensure_runtime_paths

CLASS_WEIGHT_PRIORS = {
    "cardboard": 1.5,
    "glass": 2.5,
    "metal": 2.2,
    "paper": 1.0,
    "plastic": 1.2,
    "trash": 1.8,
}

CLASS_FILL_PRIORS = {
    "cardboard": 0.60,
    "glass": 0.70,
    "metal": 0.65,
    "paper": 0.55,
    "plastic": 0.62,
    "trash": 0.75,
}


def _stable_unit_interval(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def _synth_location(key: str, center_lat: float, center_lon: float, radius_km: float) -> tuple[float, float]:
    radius_deg = radius_km / 111.0
    u = _stable_unit_interval(f"{key}:u")
    v = _stable_unit_interval(f"{key}:v")
    angle = 2.0 * math.pi * u
    distance = radius_deg * math.sqrt(v)
    lat = center_lat + distance * math.cos(angle)
    lon = center_lon + distance * math.sin(angle)
    return round(lat, 6), round(lon, 6)


def _bin_id(lat: float, lon: float) -> str:
    return f"BIN-{round(lat, 3)}-{round(lon, 3)}"


def generate_waste_metadata(
    project_root: str | Path,
    prediction_csv: str | Path,
    model_name: str,
    scenario_name: str,
    output_name: Optional[str] = None,
    location_map_csv: Optional[str | Path] = None,
    city_center_lat: float = 12.9716,
    city_center_lon: float = 77.5946,
    radius_km: float = 15.0,
) -> dict[str, str]:
    runtime_paths = ensure_runtime_paths(project_root)
    prediction_path = Path(prediction_csv).resolve()
    predictions = pd.read_csv(prediction_path)
    if predictions.empty:
        raise ValueError(f"No predictions found in {prediction_path}")

    location_map = None
    if location_map_csv is not None:
        location_map = pd.read_csv(location_map_csv)

    generated_at = datetime.now(timezone.utc).isoformat()
    rows = []
    for row_index, row in predictions.reset_index(drop=True).iterrows():
        source_key = str(row.get("source_image_path", row.get("image_path", row_index)))
        image_key = str(row.get("image_id", row_index))
        lookup_key = str(row.get("source_image_path", row.get("image_path", "")))

        if location_map is not None and not location_map.empty and "source_image_path" in location_map.columns:
            matched = location_map[location_map["source_image_path"] == lookup_key]
            if not matched.empty:
                lat = float(matched.iloc[0]["latitude"])
                lon = float(matched.iloc[0]["longitude"])
            else:
                lat, lon = _synth_location(source_key, city_center_lat, city_center_lon, radius_km)
        else:
            lat, lon = _synth_location(source_key, city_center_lat, city_center_lon, radius_km)

        label = str(row.get("predicted_label", row.get("canonical_label", "trash"))).strip().lower()
        confidence = float(row.get("confidence", 0.0))
        weight_prior = CLASS_WEIGHT_PRIORS.get(label, 1.5)
        fill_prior = CLASS_FILL_PRIORS.get(label, 0.6)
        estimated_weight_kg = round(weight_prior * (0.6 + confidence), 3)
        estimated_fill_level = round(min(0.99, fill_prior * (0.75 + confidence / 2.0)), 3)

        rows.append(
            {
                "detection_id": f"{scenario_name}-{model_name}-{row_index:07d}",
                "scenario": scenario_name,
                "model_name": model_name,
                "generated_at": generated_at,
                "image_id": str(image_key),
                "image_path": str(row.get("image_path", "")),
                "source_image_path": str(row.get("source_image_path", row.get("image_path", ""))),
                "predicted_label": label,
                "confidence": confidence,
                "bbox_x1": float(row.get("bbox_x1", 0.0)),
                "bbox_y1": float(row.get("bbox_y1", 0.0)),
                "bbox_x2": float(row.get("bbox_x2", 0.0)),
                "bbox_y2": float(row.get("bbox_y2", 0.0)),
                "latitude": lat,
                "longitude": lon,
                "bin_id": _bin_id(lat, lon),
                "estimated_weight_kg": estimated_weight_kg,
                "estimated_fill_level": estimated_fill_level,
                "status": "detected",
                "metadata_source": "joined_location_map" if location_map is not None else "synthetic_location_bootstrap",
            }
        )

    metadata_df = pd.DataFrame(rows)
    stem = output_name or f"{scenario_name}_{model_name}_metadata"
    csv_path = runtime_paths.metadata_dir / f"{stem}.csv"
    json_path = runtime_paths.metadata_dir / f"{stem}.json"
    metadata_df.to_csv(csv_path, index=False)
    json_path.write_text(metadata_df.to_json(orient="records", indent=2), encoding="utf-8")

    summary = summarize_metadata(metadata_df)
    summary_path = runtime_paths.metadata_dir / f"{stem}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "metadata_csv": str(csv_path.resolve()),
        "metadata_json": str(json_path.resolve()),
        "summary_json": str(summary_path.resolve()),
    }


def summarize_metadata(metadata: str | Path | pd.DataFrame) -> dict:
    if isinstance(metadata, pd.DataFrame):
        df = metadata.copy()
    else:
        df = pd.read_csv(metadata)

    if df.empty:
        return {
            "num_records": 0,
            "class_counts": {},
            "average_confidence": 0.0,
            "average_fill_level": 0.0,
        }

    return {
        "num_records": int(len(df)),
        "class_counts": {
            str(label): int(count)
            for label, count in df["predicted_label"].value_counts().sort_index().items()
        },
        "average_confidence": float(df["confidence"].mean()),
        "average_fill_level": float(df["estimated_fill_level"].mean()),
        "num_bins": int(df["bin_id"].nunique()),
    }
