from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from torchvision import models

from src.data_layer import CANONICAL_CLASSES, create_dataloaders

from .common import (
    ensure_results_layout,
    maybe_compute_flops,
    normalize_torch_device,
    write_json,
)


def _build_model(num_classes: int) -> nn.Module:
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def _evaluate(model: nn.Module, loader, device: str) -> tuple[dict, pd.DataFrame]:
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    rows = []
    total_inference_time = 0.0
    total_images = 0

    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                images, labels, metadata = batch
            else:
                images, labels = batch
                metadata = None

            images = images.to(device)
            labels = labels.to(device)
            start = time.perf_counter()
            logits = model(images)
            total_inference_time += time.perf_counter() - start
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

            total_images += images.size(0)
            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs.max(dim=1).values.cpu().tolist())

            if metadata is not None:
                batch_size = len(metadata["sample_id"])
                for idx in range(batch_size):
                    rows.append(
                        {
                            "sample_id": metadata["sample_id"][idx],
                            "dataset": metadata["dataset"][idx],
                            "image_path": metadata["image_path"][idx],
                            "source_image_path": metadata["source_image_path"][idx],
                            "ground_truth_label": CANONICAL_CLASSES[int(labels[idx].cpu().item())],
                            "predicted_label": CANONICAL_CLASSES[int(preds[idx].cpu().item())],
                            "confidence": float(probs[idx].max().cpu().item()),
                        }
                    )

    metrics = {
        "precision_weighted": float(precision_score(all_labels, all_preds, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(all_labels, all_preds, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(all_labels, all_preds, average="weighted", zero_division=0)),
        "classification_report": classification_report(
            all_labels,
            all_preds,
            target_names=list(CANONICAL_CLASSES),
            zero_division=0,
            output_dict=True,
        ),
        "avg_inference_ms": float((total_inference_time / max(total_images, 1)) * 1000.0),
    }
    return metrics, pd.DataFrame(rows)


def run_mobilenet_experiment(
    project_root: str | Path,
    scenario_name: str,
    manifest_path: str | Path,
    epochs: int = 10,
    batch_size: int = 32,
    image_size: int = 224,
    learning_rate: float = 1e-3,
    device: str | None = None,
) -> dict:
    runtime_dirs = ensure_results_layout(project_root)
    device = normalize_torch_device(device)
    dataloaders = create_dataloaders(
        manifest_path,
        batch_size=batch_size,
        image_size=image_size,
        return_metadata_splits={"test"},
    )

    model = _build_model(num_classes=len(CANONICAL_CLASSES)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    best_state = None
    best_val_f1 = -1.0
    training_start = time.perf_counter()

    for _epoch in range(1, epochs + 1):
        model.train()
        for images, labels in dataloaders["train"]:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        val_metrics, _ = _evaluate(model, dataloaders["val"], device)
        if val_metrics["f1_weighted"] > best_val_f1:
            best_val_f1 = val_metrics["f1_weighted"]
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    training_time = time.perf_counter() - training_start

    if best_state is not None:
        model.load_state_dict(best_state)

    metrics, predictions_df = _evaluate(model, dataloaders["test"], device)
    flops = maybe_compute_flops(model, (1, 3, image_size, image_size))
    num_params = sum(param.numel() for param in model.parameters() if param.requires_grad)

    scenario_checkpoint_dir = runtime_dirs["checkpoints_dir"] / scenario_name
    scenario_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = scenario_checkpoint_dir / "mobilenet_v3_small.pt"
    torch.save(model.state_dict(), checkpoint_path)

    prediction_path = runtime_dirs["predictions_dir"] / scenario_name / "mobilenet_v3_predictions.csv"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(prediction_path, index=False)

    result = {
        "status": "completed",
        "task": "classification",
        "scenario": scenario_name,
        "model": "mobilenet_v3",
        "display_name": "MobileNetV3 Small",
        "metrics": {
            "map50": None,
            "f1": metrics["f1_weighted"],
            "precision": metrics["precision_weighted"],
            "recall": metrics["recall_weighted"],
            "inference_ms": metrics["avg_inference_ms"],
            "flops": flops,
            "num_params": int(num_params),
            "training_time_s": float(training_time),
        },
        "artifacts": {
            "manifest_path": str(Path(manifest_path).resolve()),
            "checkpoint_path": str(checkpoint_path.resolve()),
            "predictions_path": str(prediction_path.resolve()),
        },
        "notes": [
            "mAP@0.5 is not reported for MobileNetV3 because it is evaluated as a classifier, not a detector.",
            "Prediction CSV is designed to feed the later waste metadata layer.",
        ],
    }
    metrics_path = runtime_dirs["metrics_dir"] / scenario_name / "mobilenet_v3.json"
    write_json(result, metrics_path)
    return result
