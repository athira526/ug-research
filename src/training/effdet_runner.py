from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from src.data_layer import CANONICAL_CLASSES

from .common import ensure_results_layout, maybe_compute_flops, normalize_torch_device, write_json
from .detection_metrics import compute_detection_metrics


class EfficientDetCocoDataset(Dataset):
    def __init__(
        self,
        annotation_path: str | Path,
        scenario_dir: str | Path,
        image_size: int = 512,
        is_training: bool = False,
    ) -> None:
        self.annotation_path = Path(annotation_path).resolve()
        self.scenario_dir = Path(scenario_dir).resolve()
        self.image_size = int(image_size)
        self.is_training = is_training

        with self.annotation_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        self.images = sorted(payload.get("images", []), key=lambda item: int(item["id"]))
        self.annotations_by_image = defaultdict(list)
        for ann in payload.get("annotations", []):
            self.annotations_by_image[int(ann["image_id"])].append(ann)

        export_manifest = self.scenario_dir / "manifests" / "exported_files.csv"
        self.export_info = {}
        if export_manifest.exists():
            export_df = pd.read_csv(export_manifest)
            for _, row in export_df.iterrows():
                self.export_info[Path(row["export_image_path"]).name] = {
                    "dataset": row["dataset"],
                    "source_image_path": row["source_image_path"],
                }

        self.mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image_meta = self.images[index]
        image_id = int(image_meta["id"])
        image_path = self.scenario_dir / image_meta["file_name"]

        with Image.open(image_path) as pil_image:
            image = pil_image.convert("RGB")

        original_width, original_height = image.size
        resize_scale = self.image_size / max(original_width, original_height)
        resized_width = max(1, int(round(original_width * resize_scale)))
        resized_height = max(1, int(round(original_height * resize_scale)))
        image = image.resize((resized_width, resized_height), Image.BILINEAR)

        canvas = Image.new("RGB", (self.image_size, self.image_size), color=(114, 114, 114))
        canvas.paste(image, (0, 0))

        image_tensor = TF.to_tensor(canvas)
        image_tensor = TF.normalize(image_tensor, mean=self.mean.flatten().tolist(), std=self.std.flatten().tolist())

        boxes = []
        labels = []
        for ann in self.annotations_by_image.get(image_id, []):
            x, y, w, h = [float(value) for value in ann["bbox"]]
            x1 = x * resize_scale
            y1 = y * resize_scale
            x2 = (x + w) * resize_scale
            y2 = (y + h) * resize_scale
            boxes.append([y1, x1, y2, x2])
            labels.append(int(ann["category_id"]))

        bbox_tensor = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)
        cls_tensor = torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)

        export_key = Path(image_meta["file_name"]).name
        export_info = self.export_info.get(export_key, {})
        metadata = {
            "image_id": image_id,
            "image_path": str(image_path.resolve()),
            "dataset": export_info.get("dataset", ""),
            "source_image_path": export_info.get("source_image_path", str(image_path.resolve())),
        }

        target = {
            "bbox": bbox_tensor,
            "cls": cls_tensor,
            "img_scale": torch.tensor(1.0 / resize_scale, dtype=torch.float32),
            "img_size": torch.tensor([float(original_width), float(original_height)], dtype=torch.float32),
        }
        return image_tensor, target, metadata


def _collate_effdet(batch):
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    metadata = [item[2] for item in batch]

    max_boxes = max((target["bbox"].shape[0] for target in targets), default=0)
    max_boxes = max(max_boxes, 1)
    batch_size = len(batch)

    bbox = torch.zeros((batch_size, max_boxes, 4), dtype=torch.float32)
    cls = torch.full((batch_size, max_boxes), -1, dtype=torch.int64)
    img_scale = torch.zeros((batch_size,), dtype=torch.float32)
    img_size = torch.zeros((batch_size, 2), dtype=torch.float32)

    for idx, target in enumerate(targets):
        num_boxes = target["bbox"].shape[0]
        if num_boxes > 0:
            bbox[idx, :num_boxes] = target["bbox"]
            cls[idx, :num_boxes] = target["cls"]
        img_scale[idx] = target["img_scale"]
        img_size[idx] = target["img_size"]

    target_batch = {
        "bbox": bbox,
        "cls": cls,
        "img_scale": img_scale,
        "img_size": img_size,
    }
    return images, target_batch, metadata


def _move_target_to_device(target: dict, device: str) -> dict:
    return {
        key: value.to(device)
        for key, value in target.items()
    }


def _build_dataloaders(
    scenario_dir: str | Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
) -> dict[str, DataLoader]:
    scenario_dir = Path(scenario_dir).resolve()
    datasets = {}
    for split in ["train", "val", "test"]:
        annotation_path = scenario_dir / "annotations" / f"instances_{split}.json"
        datasets[split] = EfficientDetCocoDataset(
            annotation_path=annotation_path,
            scenario_dir=scenario_dir,
            image_size=image_size,
            is_training=(split == "train"),
        )

    return {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=_collate_effdet,
        )
        for split, dataset in datasets.items()
    }


def _create_train_model(image_size: int):
    try:
        from effdet import create_model
    except ImportError as exc:
        raise RuntimeError("effdet is required to run EfficientDet experiments.") from exc

    return create_model(
        "tf_efficientdet_d0",
        bench_task="train",
        num_classes=len(CANONICAL_CLASSES),
        pretrained=True,
        image_size=(image_size, image_size),
    )


def _create_predict_model(image_size: int):
    try:
        from effdet import create_model
    except ImportError as exc:
        raise RuntimeError("effdet is required to run EfficientDet experiments.") from exc

    return create_model(
        "tf_efficientdet_d0",
        bench_task="predict",
        num_classes=len(CANONICAL_CLASSES),
        pretrained=False,
        image_size=(image_size, image_size),
    )


def _unwrap_model(model):
    try:
        from effdet import unwrap_bench
    except ImportError as exc:
        raise RuntimeError("effdet is required to run EfficientDet experiments.") from exc
    return unwrap_bench(model)


def _evaluate_loss(model, loader: DataLoader, device: str, amp_enabled: bool) -> float:
    model.eval()
    total_loss = 0.0
    total_images = 0
    with torch.no_grad():
        for images, target, _metadata in loader:
            images = images.to(device)
            target = _move_target_to_device(target, device)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                output = model(images, target)
            batch_size = images.size(0)
            total_loss += float(output["loss"].item()) * batch_size
            total_images += batch_size
    return total_loss / max(total_images, 1)


def _collect_predictions(
    predict_model,
    loader: DataLoader,
    device: str,
    confidence_floor: float = 0.001,
) -> tuple[pd.DataFrame, float]:
    predict_model.eval()
    rows = []
    total_inference_time = 0.0
    total_images = 0

    with torch.no_grad():
        for images, target, metadata in loader:
            images = images.to(device)
            img_info = {
                "img_scale": target["img_scale"].to(device),
                "img_size": target["img_size"].to(device),
            }
            start = time.perf_counter()
            detections = predict_model(images, img_info)
            total_inference_time += time.perf_counter() - start
            total_images += images.size(0)

            for batch_index, meta in enumerate(metadata):
                image_detections = detections[batch_index].detach().cpu().tolist()
                for det in image_detections:
                    x1, y1, x2, y2, score, class_id = det
                    if score < confidence_floor or class_id <= 0:
                        continue
                    class_id = int(class_id)
                    rows.append(
                        {
                            "image_id": int(meta["image_id"]),
                            "dataset": meta.get("dataset", ""),
                            "image_path": meta["image_path"],
                            "source_image_path": meta.get("source_image_path", meta["image_path"]),
                            "class_id": class_id,
                            "predicted_label": CANONICAL_CLASSES[class_id - 1],
                            "confidence": float(score),
                            "bbox_x1": float(x1),
                            "bbox_y1": float(y1),
                            "bbox_x2": float(x2),
                            "bbox_y2": float(y2),
                        }
                    )

    avg_inference_ms = (total_inference_time / max(total_images, 1)) * 1000.0
    return pd.DataFrame(rows), float(avg_inference_ms)


def run_efficientdet_experiment(
    project_root: str | Path,
    scenario_name: str,
    scenario_dir: str | Path,
    epochs: int = 50,
    image_size: int = 512,
    batch_size: int = 8,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    num_workers: int = 2,
    device: str | None = None,
) -> dict:
    runtime_dirs = ensure_results_layout(project_root)
    device = normalize_torch_device(device)
    scenario_dir = Path(scenario_dir).resolve()
    dataloaders = _build_dataloaders(
        scenario_dir=scenario_dir,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    train_model = _create_train_model(image_size=image_size).to(device)
    optimizer = torch.optim.AdamW(train_model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    amp_enabled = device.startswith("cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    best_state = None
    best_val_loss = float("inf")
    training_start = time.perf_counter()

    for _epoch in range(1, epochs + 1):
        train_model.train()
        for images, target, _metadata in dataloaders["train"]:
            images = images.to(device)
            target = _move_target_to_device(target, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                output = train_model(images, target)
                loss = output["loss"]
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        val_loss = _evaluate_loss(train_model, dataloaders["val"], device=device, amp_enabled=amp_enabled)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                key: value.detach().cpu()
                for key, value in _unwrap_model(train_model).state_dict().items()
            }

    training_time = time.perf_counter() - training_start

    if best_state is None:
        best_state = {
            key: value.detach().cpu()
            for key, value in _unwrap_model(train_model).state_dict().items()
        }

    predict_model = _create_predict_model(image_size=image_size).to(device)
    _unwrap_model(predict_model).load_state_dict(best_state)

    predictions_df, avg_inference_ms = _collect_predictions(
        predict_model,
        dataloaders["test"],
        device=device,
    )

    test_annotation_path = scenario_dir / "annotations" / "instances_test.json"
    detection_metrics = compute_detection_metrics(
        predictions_df=predictions_df,
        annotation_path=test_annotation_path,
        iou_threshold=0.5,
        f1_conf_threshold=0.25,
    )

    num_params = sum(param.numel() for param in _unwrap_model(predict_model).parameters() if param.requires_grad)
    flops = maybe_compute_flops(predict_model, (1, 3, image_size, image_size))

    checkpoint_dir = runtime_dirs["checkpoints_dir"] / scenario_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "efficientdet_d0_best.pth"
    torch.save(
        {
            "model_name": "tf_efficientdet_d0",
            "num_classes": len(CANONICAL_CLASSES),
            "image_size": image_size,
            "state_dict": best_state,
        },
        checkpoint_path,
    )

    prediction_dir = runtime_dirs["predictions_dir"] / scenario_name
    prediction_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = prediction_dir / "efficientdet_d0_predictions.csv"
    predictions_df.to_csv(prediction_path, index=False)

    result = {
        "status": "completed",
        "task": "detection",
        "scenario": scenario_name,
        "model": "efficientdet_d0",
        "display_name": "EfficientDet-D0",
        "metrics": {
            "map50": detection_metrics["map50"],
            "f1": detection_metrics["f1"],
            "precision": detection_metrics["precision"],
            "recall": detection_metrics["recall"],
            "inference_ms": avg_inference_ms,
            "flops": flops,
            "num_params": int(num_params),
            "training_time_s": float(training_time),
            "best_val_loss": float(best_val_loss),
            "per_class_ap50": detection_metrics["per_class_ap50"],
        },
        "artifacts": {
            "scenario_dir": str(scenario_dir),
            "annotation_path": str(test_annotation_path.resolve()),
            "checkpoint_path": str(checkpoint_path.resolve()),
            "predictions_path": str(prediction_path.resolve()),
        },
        "notes": [
            "EfficientDet-D0 uses tf_efficientdet_d0 pretrained weights with a custom 6-class detection head.",
            "Saved prediction CSV includes image paths, labels, confidences, and boxes for the later metadata generation layer.",
            "F1 is computed at confidence >= 0.25 and IoU >= 0.5.",
        ],
    }
    metrics_path = runtime_dirs["metrics_dir"] / scenario_name / "efficientdet_d0.json"
    write_json(result, metrics_path)
    return result
