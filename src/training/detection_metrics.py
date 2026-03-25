from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def _xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, w, h = box
    return [float(x), float(y), float(x + w), float(y + h)]


def _compute_iou(box_a: list[float], box_b: list[float]) -> float:
    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])
    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])
    if x_right <= x_left or y_bottom <= y_top:
        return 0.0

    intersection = (x_right - x_left) * (y_bottom - y_top)
    area_a = max(0.0, (box_a[2] - box_a[0])) * max(0.0, (box_a[3] - box_a[1]))
    area_b = max(0.0, (box_b[2] - box_b[0])) * max(0.0, (box_b[3] - box_b[1]))
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return float(intersection / union)


def _voc_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for idx in range(len(mpre) - 1, 0, -1):
        mpre[idx - 1] = max(mpre[idx - 1], mpre[idx])
    changing_points = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changing_points + 1] - mrec[changing_points]) * mpre[changing_points + 1]))


def _load_ground_truth(annotation_path: str | Path) -> tuple[dict, dict]:
    with Path(annotation_path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    categories = {int(item["id"]): item["name"] for item in payload.get("categories", [])}
    gt_by_class = defaultdict(lambda: defaultdict(list))
    for ann in payload.get("annotations", []):
        image_id = int(ann["image_id"])
        class_id = int(ann["category_id"])
        gt_by_class[class_id][image_id].append(
            {
                "bbox": _xywh_to_xyxy(ann["bbox"]),
                "matched": False,
            }
        )
    return gt_by_class, categories


def compute_detection_metrics(
    predictions_df: pd.DataFrame,
    annotation_path: str | Path,
    iou_threshold: float = 0.5,
    f1_conf_threshold: float = 0.25,
) -> dict:
    gt_by_class, categories = _load_ground_truth(annotation_path)
    if predictions_df.empty:
        return {
            "map50": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "per_class_ap50": {name: 0.0 for name in categories.values()},
            "num_predictions": 0,
        }

    predictions_df = predictions_df.copy()
    predictions_df["class_id"] = predictions_df["class_id"].astype(int)
    predictions_df["image_id"] = predictions_df["image_id"].astype(int)
    predictions_df["confidence"] = predictions_df["confidence"].astype(float)

    per_class_ap = {}
    valid_ap_values = []

    for class_id, class_name in categories.items():
        class_predictions = predictions_df[predictions_df["class_id"] == class_id].sort_values(
            by="confidence", ascending=False
        )
        gt_for_class = gt_by_class.get(class_id, {})
        total_gt = sum(len(items) for items in gt_for_class.values())

        if total_gt == 0:
            per_class_ap[class_name] = 0.0
            continue

        matched_flags = {
            image_id: [False] * len(items)
            for image_id, items in gt_for_class.items()
        }
        tp = []
        fp = []
        for _, pred in class_predictions.iterrows():
            image_id = int(pred["image_id"])
            pred_box = [
                float(pred["bbox_x1"]),
                float(pred["bbox_y1"]),
                float(pred["bbox_x2"]),
                float(pred["bbox_y2"]),
            ]
            gt_items = gt_for_class.get(image_id, [])
            best_iou = 0.0
            best_index = -1
            for idx, gt_item in enumerate(gt_items):
                if matched_flags[image_id][idx]:
                    continue
                iou = _compute_iou(pred_box, gt_item["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_index = idx

            if best_index >= 0 and best_iou >= iou_threshold:
                matched_flags[image_id][best_index] = True
                tp.append(1.0)
                fp.append(0.0)
            else:
                tp.append(0.0)
                fp.append(1.0)

        if not tp:
            per_class_ap[class_name] = 0.0
            valid_ap_values.append(0.0)
            continue

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / max(total_gt, 1)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
        ap = _voc_ap(recalls, precisions)
        per_class_ap[class_name] = ap
        valid_ap_values.append(ap)

    filtered_predictions = predictions_df[predictions_df["confidence"] >= f1_conf_threshold].sort_values(
        by="confidence", ascending=False
    )
    matched_flags = {
        class_id: {
            image_id: [False] * len(items)
            for image_id, items in gt_items.items()
        }
        for class_id, gt_items in gt_by_class.items()
    }
    true_positive = 0
    false_positive = 0
    total_gt = sum(len(items) for gt_items in gt_by_class.values() for items in gt_items.values())

    for _, pred in filtered_predictions.iterrows():
        class_id = int(pred["class_id"])
        image_id = int(pred["image_id"])
        pred_box = [
            float(pred["bbox_x1"]),
            float(pred["bbox_y1"]),
            float(pred["bbox_x2"]),
            float(pred["bbox_y2"]),
        ]
        gt_items = gt_by_class.get(class_id, {}).get(image_id, [])
        best_iou = 0.0
        best_index = -1
        for idx, gt_item in enumerate(gt_items):
            if matched_flags[class_id][image_id][idx]:
                continue
            iou = _compute_iou(pred_box, gt_item["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_index = idx

        if best_index >= 0 and best_iou >= iou_threshold:
            matched_flags[class_id][image_id][best_index] = True
            true_positive += 1
        else:
            false_positive += 1

    false_negative = max(total_gt - true_positive, 0)
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 0.0 if (precision + recall) == 0 else (2 * precision * recall) / (precision + recall)

    return {
        "map50": float(np.mean(valid_ap_values)) if valid_ap_values else 0.0,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "per_class_ap50": per_class_ap,
        "num_predictions": int(len(predictions_df)),
    }
