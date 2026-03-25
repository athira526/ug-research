from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd

from .common import ensure_results_layout, maybe_compute_flops, normalize_yolo_device, write_json

YOLO_DISPLAY_NAMES = {
    "yolov8n": "YOLOv8n",
    "yolov8m": "YOLOv8m",
}


def _evaluate_and_export_yolo(
    project_root: str | Path,
    scenario_name: str,
    model_key: str,
    data_yaml_path: str | Path,
    best_model_path: str | Path,
    image_size: int,
    batch_size: int,
    workers: int,
    yolo_device: str | int | None,
    training_time_s: float | None = None,
    export_predictions: bool = True,
) -> dict:
    runtime_dirs = ensure_results_layout(project_root)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is required to run YOLO experiments. Install the requirements first."
        ) from exc

    run_root = runtime_dirs["results_root"] / "ultralytics_runs" / scenario_name / model_key
    run_root.mkdir(parents=True, exist_ok=True)
    trained_model = YOLO(str(Path(best_model_path).resolve()))
    metrics = trained_model.val(
        data=str(Path(data_yaml_path).resolve()),
        split="test",
        imgsz=image_size,
        batch=batch_size,
        workers=workers,
        device=yolo_device,
        project=str(run_root),
        name="test_eval",
        exist_ok=True,
        verbose=False,
    )

    precision = float(getattr(metrics.box, "mp", 0.0))
    recall = float(getattr(metrics.box, "mr", 0.0))
    f1 = 0.0 if (precision + recall) == 0 else float((2 * precision * recall) / (precision + recall))
    inference_ms = None
    if hasattr(metrics, "speed") and isinstance(metrics.speed, dict):
        inference_ms = metrics.speed.get("inference")
        if inference_ms is not None:
            inference_ms = float(inference_ms)

    flops = maybe_compute_flops(trained_model.model, (1, 3, image_size, image_size))
    num_params = sum(param.numel() for param in trained_model.model.parameters())

    prediction_rows = []
    scenario_dir = Path(data_yaml_path).resolve().parent
    test_images_dir = scenario_dir / "images" / "test"
    if export_predictions and test_images_dir.exists():
        predictions = trained_model.predict(
            source=str(test_images_dir),
            imgsz=image_size,
            device=yolo_device,
            conf=0.001,
            save=False,
            stream=True,
            verbose=False,
        )
        for prediction in predictions:
            image_path = str(Path(prediction.path).resolve())
            names = prediction.names
            boxes = prediction.boxes
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls.item())
                xyxy = [float(value) for value in box.xyxy[0].tolist()]
                prediction_rows.append(
                    {
                        "image_path": image_path,
                        "predicted_label": names[class_id],
                        "class_id": class_id,
                        "confidence": float(box.conf.item()),
                        "bbox_x1": xyxy[0],
                        "bbox_y1": xyxy[1],
                        "bbox_x2": xyxy[2],
                        "bbox_y2": xyxy[3],
                    }
                )

    prediction_path = runtime_dirs["predictions_dir"] / scenario_name / f"{model_key}_predictions.csv"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(prediction_rows).to_csv(prediction_path, index=False)

    result = {
        "status": "completed",
        "task": "detection",
        "scenario": scenario_name,
        "model": model_key,
        "display_name": YOLO_DISPLAY_NAMES.get(model_key, model_key),
        "metrics": {
            "map50": float(getattr(metrics.box, "map50", 0.0)),
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "inference_ms": inference_ms,
            "flops": flops,
            "num_params": int(num_params),
            "training_time_s": training_time_s,
        },
        "artifacts": {
            "data_yaml": str(Path(data_yaml_path).resolve()),
            "best_model_path": str(Path(best_model_path).resolve()),
            "predictions_path": str(prediction_path.resolve()),
        },
        "notes": [
            "Prediction CSV contains detector outputs for downstream metadata generation.",
        ],
    }
    metrics_path = runtime_dirs["metrics_dir"] / scenario_name / f"{model_key}.json"
    write_json(result, metrics_path)
    return result


def run_yolo_experiment(
    project_root: str | Path,
    scenario_name: str,
    model_key: str,
    data_yaml_path: str | Path,
    epochs: int = 50,
    image_size: int = 640,
    batch_size: int = 16,
    workers: int = 0,
    device: str | None = None,
) -> dict:
    runtime_dirs = ensure_results_layout(project_root)
    yolo_config_dir = runtime_dirs["results_root"] / "ultralytics_config"
    yolo_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(yolo_config_dir)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is required to run YOLO experiments. Install the requirements first."
        ) from exc

    yolo_device = normalize_yolo_device(device)
    weights = {"yolov8n": "yolov8n.pt", "yolov8m": "yolov8m.pt"}[model_key]

    run_root = runtime_dirs["results_root"] / "ultralytics_runs" / scenario_name / model_key
    run_root.mkdir(parents=True, exist_ok=True)

    model = YOLO(weights)
    training_start = time.perf_counter()
    train_results = model.train(
        data=str(Path(data_yaml_path).resolve()),
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        workers=workers,
        device=yolo_device,
        project=str(run_root),
        name="train",
        exist_ok=True,
        verbose=True,
    )
    training_time_s = time.perf_counter() - training_start

    best_model_path = Path(train_results.save_dir) / "weights" / "best.pt"
    return _evaluate_and_export_yolo(
        project_root=project_root,
        scenario_name=scenario_name,
        model_key=model_key,
        data_yaml_path=data_yaml_path,
        best_model_path=best_model_path,
        image_size=image_size,
        batch_size=batch_size,
        workers=workers,
        yolo_device=yolo_device,
        training_time_s=training_time_s,
        export_predictions=True,
    )


def recover_yolo_experiment(
    project_root: str | Path,
    scenario_name: str,
    model_key: str,
    data_yaml_path: str | Path,
    best_model_path: str | Path,
    image_size: int = 640,
    batch_size: int = 16,
    workers: int = 0,
    device: str | None = None,
    export_predictions: bool = True,
) -> dict:
    runtime_dirs = ensure_results_layout(project_root)
    yolo_config_dir = runtime_dirs["results_root"] / "ultralytics_config"
    yolo_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(yolo_config_dir)
    return _evaluate_and_export_yolo(
        project_root=project_root,
        scenario_name=scenario_name,
        model_key=model_key,
        data_yaml_path=data_yaml_path,
        best_model_path=best_model_path,
        image_size=image_size,
        batch_size=batch_size,
        workers=workers,
        yolo_device=normalize_yolo_device(device),
        training_time_s=None,
        export_predictions=export_predictions,
    )
