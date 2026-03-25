from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml
from PIL import Image

from .config import (
    CANONICAL_CLASSES,
    CLASS_TO_INDEX,
    CROSS_DATASET_TRAIN_VAL_RATIOS,
    DEFAULT_SPLIT_RATIOS,
    IMAGE_SUFFIXES,
    MIN_TACO_AREA_RATIO,
    ProjectPaths,
    default_paths,
)
from .splits import build_combined_source_to_target_manifest, build_cross_dataset_manifest
from .taxonomy import map_taco_category, map_trashnet_label, normalize_label
from .trashnet_source import DEFAULT_HF_TRASHNET_SPLIT, resolve_trashnet_dir

DETECTION_SCENARIOS = {
    "trashnet_to_taco": {
        "description": "Train on TrashNet and test on TACO.",
    },
    "taco_to_trashnet": {
        "description": "Train on TACO and test on TrashNet.",
    },
    "combined_to_taco": {
        "description": "Train on TrashNet plus TACO train/val and test on TACO test.",
    },
}


def _list_image_files(root: Path) -> list[Path]:
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _find_taco_annotation_file(taco_dir: Path) -> Path:
    candidates = sorted(taco_dir.rglob("*.json"))
    if not candidates:
        raise FileNotFoundError(f"No JSON annotation file found under {taco_dir}")

    scored = []
    for path in candidates:
        score = 0
        name = path.name.lower()
        if "annot" in name:
            score += 3
        if "taco" in name:
            score += 2
        if path.parent.name.lower() == "annotations":
            score += 1
        scored.append((score, path))

    scored.sort(key=lambda item: (-item[0], len(str(item[1])), str(item[1])))
    return scored[0][1]


def _build_taco_image_index(taco_dir: Path) -> dict[str, Path]:
    index = {}
    for image_path in _list_image_files(taco_dir):
        resolved = image_path.resolve()
        relative = image_path.relative_to(taco_dir).as_posix()
        index.setdefault(relative, resolved)
        index.setdefault(image_path.name, resolved)
    return index


def _resolve_taco_image_path(file_name: str, image_index: dict[str, Path]) -> Optional[Path]:
    normalized = Path(file_name).as_posix()
    if normalized in image_index:
        return image_index[normalized]
    basename = Path(file_name).name
    return image_index.get(basename)


def _clamp_bbox(width: int, height: int, bbox: list[float]) -> Optional[tuple[int, int, int, int]]:
    if len(bbox) != 4:
        return None

    x, y, w, h = bbox
    left = max(0, int(round(x)))
    top = max(0, int(round(y)))
    right = min(width, int(round(x + w)))
    bottom = min(height, int(round(y + h)))
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


def build_trashnet_detection_tables(trashnet_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not trashnet_dir.exists():
        raise FileNotFoundError(f"TrashNet directory not found: {trashnet_dir}")

    image_rows = []
    annotation_rows = []
    sample_index = 0

    for class_dir in sorted(path for path in trashnet_dir.rglob("*") if path.is_dir()):
        canonical_label = map_trashnet_label(class_dir.name)
        if canonical_label is None:
            continue

        for image_path in _list_image_files(class_dir):
            sample_index += 1
            with Image.open(image_path) as pil_image:
                width, height = pil_image.size

            image_id = f"trashnet_{sample_index:07d}"
            image_rows.append(
                {
                    "image_id": image_id,
                    "dataset": "trashnet",
                    "image_path": str(image_path.resolve()),
                    "source_image_path": str(image_path.resolve()),
                    "source_image_id": image_path.stem,
                    "group_id": image_id,
                    "width": width,
                    "height": height,
                }
            )
            annotation_rows.append(
                {
                    "annotation_id": f"trashnet_ann_{sample_index:07d}",
                    "image_id": image_id,
                    "dataset": "trashnet",
                    "group_id": image_id,
                    "canonical_label": canonical_label,
                    "class_id": CLASS_TO_INDEX[canonical_label],
                    "original_label": normalize_label(class_dir.name),
                    "mapping_reason": "folder",
                    "bbox_x": 0,
                    "bbox_y": 0,
                    "bbox_w": width,
                    "bbox_h": height,
                    "area": width * height,
                }
            )

    if not image_rows:
        raise RuntimeError(f"No TrashNet detection images found in {trashnet_dir}")

    return pd.DataFrame(image_rows), pd.DataFrame(annotation_rows)


def build_taco_detection_tables(
    taco_dir: Path,
    default_unmapped_label: Optional[str] = None,
    min_area_ratio: float = MIN_TACO_AREA_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not taco_dir.exists():
        raise FileNotFoundError(f"TACO directory not found: {taco_dir}")

    annotation_file = _find_taco_annotation_file(taco_dir)
    with annotation_file.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    images = {entry["id"]: entry for entry in payload.get("images", [])}
    categories = {entry["id"]: entry for entry in payload.get("categories", [])}
    image_index = _build_taco_image_index(taco_dir)

    image_rows_by_id = {}
    annotation_rows = []
    mapping_rows = []

    for annotation in payload.get("annotations", []):
        image_meta = images.get(annotation.get("image_id"))
        category_meta = categories.get(annotation.get("category_id"))
        if image_meta is None or category_meta is None:
            continue

        original_label = category_meta.get("name", "")
        supercategory = category_meta.get("supercategory", "")
        canonical_label, mapping_reason = map_taco_category(
            original_label,
            supercategory=supercategory,
            default_unmapped_label=default_unmapped_label,
        )

        mapping_rows.append(
            {
                "original_label": normalize_label(original_label),
                "source_supercategory": normalize_label(supercategory),
                "canonical_label": canonical_label or "",
                "mapping_reason": mapping_reason,
                "annotation_id": annotation.get("id", ""),
            }
        )

        if canonical_label is None:
            continue

        image_path = _resolve_taco_image_path(image_meta.get("file_name", ""), image_index)
        if image_path is None:
            continue

        width = int(image_meta.get("width", 0) or 0)
        height = int(image_meta.get("height", 0) or 0)
        if width <= 0 or height <= 0:
            with Image.open(image_path) as pil_image:
                width, height = pil_image.size

        clamped_bbox = _clamp_bbox(width, height, annotation.get("bbox") or [])
        if clamped_bbox is None:
            continue

        bbox_area = clamped_bbox[2] * clamped_bbox[3]
        area_ratio = bbox_area / max(1, width * height)
        if area_ratio < min_area_ratio:
            continue

        image_id = f"taco_{image_meta['id']:07d}"
        image_rows_by_id.setdefault(
            image_id,
            {
                "image_id": image_id,
                "dataset": "taco",
                "image_path": str(image_path.resolve()),
                "source_image_path": str(image_path.resolve()),
                "source_image_id": image_meta.get("id", ""),
                "group_id": image_id,
                "width": width,
                "height": height,
            },
        )
        annotation_rows.append(
            {
                "annotation_id": f"taco_ann_{annotation['id']:07d}",
                "image_id": image_id,
                "dataset": "taco",
                "group_id": image_id,
                "canonical_label": canonical_label,
                "class_id": CLASS_TO_INDEX[canonical_label],
                "original_label": normalize_label(original_label),
                "mapping_reason": mapping_reason,
                "bbox_x": clamped_bbox[0],
                "bbox_y": clamped_bbox[1],
                "bbox_w": clamped_bbox[2],
                "bbox_h": clamped_bbox[3],
                "area": bbox_area,
            }
        )

    if not annotation_rows:
        raise RuntimeError(
            "No usable TACO detection annotations were prepared. "
            "Check the annotation file, image paths, and TACO class mapping."
        )

    mapping_df = pd.DataFrame(mapping_rows)
    if not mapping_df.empty:
        mapping_df = (
            mapping_df.groupby(
                ["original_label", "source_supercategory", "canonical_label", "mapping_reason"],
                dropna=False,
            )
            .size()
            .reset_index(name="num_annotations")
            .sort_values(
                by=["mapping_reason", "num_annotations", "original_label"],
                ascending=[True, False, True],
            )
            .reset_index(drop=True)
        )

    return pd.DataFrame(image_rows_by_id.values()), pd.DataFrame(annotation_rows), mapping_df


def _scenario_annotation_manifest(annotations_df: pd.DataFrame, scenario_name: str) -> pd.DataFrame:
    if scenario_name == "trashnet_to_taco":
        return build_cross_dataset_manifest(
            annotations_df,
            train_dataset="trashnet",
            test_dataset="taco",
            train_val_ratios=CROSS_DATASET_TRAIN_VAL_RATIOS,
            label_col="canonical_label",
            group_col="group_id",
        )
    if scenario_name == "taco_to_trashnet":
        return build_cross_dataset_manifest(
            annotations_df,
            train_dataset="taco",
            test_dataset="trashnet",
            train_val_ratios=CROSS_DATASET_TRAIN_VAL_RATIOS,
            label_col="canonical_label",
            group_col="group_id",
        )
    if scenario_name == "combined_to_taco":
        return build_combined_source_to_target_manifest(
            annotations_df,
            target_dataset="taco",
            extra_datasets=["trashnet"],
            target_ratios=DEFAULT_SPLIT_RATIOS,
            extra_train_val_ratios=CROSS_DATASET_TRAIN_VAL_RATIOS,
            label_col="canonical_label",
            group_col="group_id",
        )
    raise ValueError(f"Unsupported detection scenario: {scenario_name}")


def _export_scenario_dataset(
    scenario_name: str,
    output_root: Path,
    images_df: pd.DataFrame,
    annotations_df: pd.DataFrame,
) -> dict[str, str]:
    scenario_dir = output_root / scenario_name
    images_dir = scenario_dir / "images"
    labels_dir = scenario_dir / "labels"
    annotations_dir = scenario_dir / "annotations"
    manifests_dir = scenario_dir / "manifests"
    for path in [images_dir, labels_dir, annotations_dir, manifests_dir]:
        path.mkdir(parents=True, exist_ok=True)

    scenario_annotations = _scenario_annotation_manifest(annotations_df, scenario_name).copy()
    split_by_image = scenario_annotations.groupby("image_id")["split"].first().to_dict()
    scenario_images = images_df[images_df["image_id"].isin(split_by_image)].copy()
    scenario_images["split"] = scenario_images["image_id"].map(split_by_image)

    coco_by_split = {
        split_name: {
            "images": [],
            "annotations": [],
            "categories": [{"id": idx + 1, "name": label} for idx, label in enumerate(CANONICAL_CLASSES)],
        }
        for split_name in ["train", "val", "test"]
    }

    image_id_lookup = {}
    annotation_id_counter = 1
    export_rows = []

    for _, image_row in scenario_images.sort_values(by=["split", "dataset", "image_id"]).iterrows():
        split = image_row["split"]
        split_images_dir = images_dir / split
        split_labels_dir = labels_dir / split
        split_images_dir.mkdir(parents=True, exist_ok=True)
        split_labels_dir.mkdir(parents=True, exist_ok=True)

        source_path = Path(image_row["image_path"])
        export_name = f"{image_row['dataset']}_{image_row['image_id']}{source_path.suffix.lower()}"
        export_image_path = split_images_dir / export_name
        shutil.copy2(source_path, export_image_path)

        export_label_path = split_labels_dir / f"{Path(export_name).stem}.txt"
        image_annotations = scenario_annotations[scenario_annotations["image_id"] == image_row["image_id"]].copy()
        yolo_lines = []

        coco_image_id = len(coco_by_split[split]["images"]) + 1
        image_id_lookup[image_row["image_id"]] = coco_image_id
        coco_by_split[split]["images"].append(
            {
                "id": coco_image_id,
                "file_name": f"images/{split}/{export_name}",
                "width": int(image_row["width"]),
                "height": int(image_row["height"]),
            }
        )

        for _, ann_row in image_annotations.iterrows():
            class_id = int(ann_row["class_id"])
            width = float(image_row["width"])
            height = float(image_row["height"])
            x = float(ann_row["bbox_x"])
            y = float(ann_row["bbox_y"])
            w = float(ann_row["bbox_w"])
            h = float(ann_row["bbox_h"])

            x_center = (x + w / 2.0) / width
            y_center = (y + h / 2.0) / height
            w_norm = w / width
            h_norm = h / height
            yolo_lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"
            )

            coco_by_split[split]["annotations"].append(
                {
                    "id": annotation_id_counter,
                    "image_id": coco_image_id,
                    "category_id": class_id + 1,
                    "bbox": [x, y, w, h],
                    "area": float(ann_row["area"]),
                    "iscrowd": 0,
                }
            )
            annotation_id_counter += 1

        export_label_path.write_text("\n".join(yolo_lines), encoding="utf-8")
        export_rows.append(
            {
                "image_id": image_row["image_id"],
                "dataset": image_row["dataset"],
                "split": split,
                "source_image_path": image_row["source_image_path"],
                "export_image_path": str(export_image_path.resolve()),
                "export_label_path": str(export_label_path.resolve()),
            }
        )

    data_yaml = {
        "path": str(scenario_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {idx: label for idx, label in enumerate(CANONICAL_CLASSES)},
        "nc": len(CANONICAL_CLASSES),
    }
    data_yaml_path = scenario_dir / "data.yaml"
    data_yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    scenario_annotations.to_csv(manifests_dir / "detection_annotations.csv", index=False)
    scenario_images.to_csv(manifests_dir / "detection_images.csv", index=False)
    pd.DataFrame(export_rows).to_csv(manifests_dir / "exported_files.csv", index=False)

    for split, coco_payload in coco_by_split.items():
        annotation_path = annotations_dir / f"instances_{split}.json"
        annotation_path.write_text(json.dumps(coco_payload, indent=2), encoding="utf-8")

    return {
        "scenario_dir": str(scenario_dir.resolve()),
        "data_yaml": str(data_yaml_path.resolve()),
        "annotations_dir": str(annotations_dir.resolve()),
        "manifests_dir": str(manifests_dir.resolve()),
    }


def prepare_detection_data(
    project_root: str | Path,
    trashnet_dir: Optional[str | Path] = None,
    taco_dir: Optional[str | Path] = None,
    default_unmapped_label: Optional[str] = None,
    trashnet_hf_dataset: Optional[str] = None,
    trashnet_hf_split: str = DEFAULT_HF_TRASHNET_SPLIT,
) -> dict[str, str]:
    paths = default_paths(project_root)
    detection_root = paths.processed_dir / "detection_exports"
    detection_root.mkdir(parents=True, exist_ok=True)

    resolved_trashnet_dir = resolve_trashnet_dir(
        trashnet_dir if trashnet_dir else paths.trashnet_dir,
        hf_dataset=trashnet_hf_dataset,
        hf_split=trashnet_hf_split,
    )
    resolved_taco_dir = Path(taco_dir).resolve() if taco_dir else paths.taco_dir

    trashnet_images, trashnet_annotations = build_trashnet_detection_tables(resolved_trashnet_dir)
    taco_images, taco_annotations, mapping_df = build_taco_detection_tables(
        resolved_taco_dir,
        default_unmapped_label=default_unmapped_label,
    )

    all_images = pd.concat([trashnet_images, taco_images], ignore_index=True)
    all_annotations = pd.concat([trashnet_annotations, taco_annotations], ignore_index=True)

    master_dir = detection_root / "master"
    master_dir.mkdir(parents=True, exist_ok=True)
    all_images.to_csv(master_dir / "detection_images.csv", index=False)
    all_annotations.to_csv(master_dir / "detection_annotations.csv", index=False)
    if not mapping_df.empty:
        mapping_df.to_csv(master_dir / "taco_mapping_audit.csv", index=False)

    scenario_outputs = {}
    for scenario_name in DETECTION_SCENARIOS:
        scenario_outputs[scenario_name] = _export_scenario_dataset(
            scenario_name,
            detection_root,
            all_images,
            all_annotations,
        )

    summary = {
        "num_images": int(len(all_images)),
        "num_annotations": int(len(all_annotations)),
        "dataset_image_counts": {
            str(dataset): int(count)
            for dataset, count in all_images["dataset"].value_counts().sort_index().items()
        },
        "dataset_annotation_counts": {
            str(dataset): int(count)
            for dataset, count in all_annotations["dataset"].value_counts().sort_index().items()
        },
        "scenario_outputs": scenario_outputs,
    }
    summary_path = detection_root / "detection_preparation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    outputs = {
        "master_dir": str(master_dir.resolve()),
        "summary": str(summary_path.resolve()),
    }
    for scenario_name, scenario_paths in scenario_outputs.items():
        outputs[f"{scenario_name}_data_yaml"] = scenario_paths["data_yaml"]
        outputs[f"{scenario_name}_scenario_dir"] = scenario_paths["scenario_dir"]
    return outputs
