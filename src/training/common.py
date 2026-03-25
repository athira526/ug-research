from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCENARIO_SPECS = {
    "trashnet_to_taco": {
        "display_name": "Train TrashNet -> Test TACO",
        "classification_key": "trashnet_to_taco",
        "detection_key": "trashnet_to_taco",
    },
    "taco_to_trashnet": {
        "display_name": "Train TACO -> Test TrashNet",
        "classification_key": "taco_to_trashnet",
        "detection_key": "taco_to_trashnet",
    },
    "combined_to_taco": {
        "display_name": "Train TrashNet+TACO -> Test TACO",
        "classification_key": "combined_to_taco",
        "detection_key": "combined_to_taco",
    },
}

MODEL_SPECS = {
    "yolov8n": {
        "task": "detection",
        "display_name": "YOLOv8n",
        "weights": "yolov8n.pt",
    },
    "yolov8m": {
        "task": "detection",
        "display_name": "YOLOv8m",
        "weights": "yolov8m.pt",
    },
    "efficientdet_d0": {
        "task": "detection",
        "display_name": "EfficientDet-D0",
        "weights": "tf_efficientdet_d0",
    },
    "mobilenet_v3": {
        "task": "classification",
        "display_name": "MobileNetV3 Small",
        "weights": None,
    },
}


def ensure_results_layout(project_root: str | Path) -> dict[str, Path]:
    root = Path(project_root).resolve()
    results_root = root / "results"
    checkpoints_dir = results_root / "checkpoints"
    predictions_dir = results_root / "predictions"
    metrics_dir = results_root / "metrics"
    reports_dir = results_root / "reports"
    for path in [results_root, checkpoints_dir, predictions_dir, metrics_dir, reports_dir]:
        path.mkdir(parents=True, exist_ok=True)
    return {
        "results_root": results_root,
        "checkpoints_dir": checkpoints_dir,
        "predictions_dir": predictions_dir,
        "metrics_dir": metrics_dir,
        "reports_dir": reports_dir,
    }


def make_json_safe(value: Any) -> Any:
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - optional dependency in helper
        np = None

    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [make_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if np is not None and isinstance(value, np.generic):
        return value.item()
    return value


def write_json(payload: Any, path: str | Path) -> None:
    resolved_path = Path(path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_path.write_text(json.dumps(make_json_safe(payload), indent=2), encoding="utf-8")


def maybe_compute_flops(model, input_shape: tuple[int, ...]) -> float | None:
    try:
        from thop import profile
        import torch
    except ImportError:
        return None

    try:
        device = next(model.parameters()).device
        dummy = torch.randn(*input_shape, device=device)
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
        return float(flops)
    except Exception:
        return None


def normalize_torch_device(device: str | None) -> str:
    try:
        import torch
    except ImportError:
        return "cpu"

    if device is None or str(device).strip() == "":
        return "cuda" if torch.cuda.is_available() else "cpu"

    normalized = str(device).strip().lower()
    if normalized.isdigit():
        return f"cuda:{normalized}"
    if normalized.startswith("cuda:") or normalized in {"cuda", "cpu", "mps"}:
        return normalized
    if "," in normalized and all(part.strip().isdigit() for part in normalized.split(",")):
        first_index = normalized.split(",")[0].strip()
        return f"cuda:{first_index}"
    return normalized


def normalize_yolo_device(device: str | None) -> str | int | None:
    if device is None or str(device).strip() == "":
        return None

    normalized = str(device).strip().lower()
    if normalized.isdigit():
        return int(normalized)
    if normalized.startswith("cuda:"):
        suffix = normalized.split(":", 1)[1]
        if suffix.isdigit():
            return int(suffix)
    return str(device).strip()
