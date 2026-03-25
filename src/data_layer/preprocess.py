from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
from PIL import Image

from .config import (
    CROSS_DATASET_TRAIN_VAL_RATIOS,
    DEFAULT_SPLIT_RATIOS,
    IMAGE_SUFFIXES,
    MIN_TACO_AREA_RATIO,
    MIN_TACO_CROP_SIZE,
    ProjectPaths,
    default_paths,
)
from .splits import (
    assign_group_stratified_splits,
    build_combined_source_to_target_manifest,
    build_cross_dataset_manifest,
)
from .taxonomy import map_taco_category, map_trashnet_label, normalize_label
from .trashnet_source import DEFAULT_HF_TRASHNET_SPLIT, resolve_trashnet_dir


def _ensure_directories(paths: ProjectPaths) -> None:
    paths.manifests_dir.mkdir(parents=True, exist_ok=True)
    paths.taco_crops_dir.mkdir(parents=True, exist_ok=True)


def _list_image_files(root: Path) -> list[Path]:
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def build_trashnet_manifest(trashnet_dir: Path) -> pd.DataFrame:
    if not trashnet_dir.exists():
        raise FileNotFoundError(f"TrashNet directory not found: {trashnet_dir}")

    records = []
    sample_index = 0
    for class_dir in sorted(path for path in trashnet_dir.rglob("*") if path.is_dir()):
        canonical_label = map_trashnet_label(class_dir.name)
        if canonical_label is None:
            continue
        for image_path in _list_image_files(class_dir):
            sample_index += 1
            records.append(
                {
                    "sample_id": f"trashnet_{sample_index:07d}",
                    "dataset": "trashnet",
                    "image_path": str(image_path.resolve()),
                    "source_image_path": str(image_path.resolve()),
                    "source_image_id": image_path.stem,
                    "annotation_id": "",
                    "group_id": f"trashnet:{image_path.stem}:{sample_index}",
                    "original_label": normalize_label(class_dir.name),
                    "source_supercategory": "",
                    "canonical_label": canonical_label,
                    "mapping_reason": "folder",
                    "bbox_x": "",
                    "bbox_y": "",
                    "bbox_w": "",
                    "bbox_h": "",
                    "bbox_area_ratio": "",
                }
            )

    if not records:
        raise RuntimeError(
            f"No TrashNet images found under class folders in {trashnet_dir}"
        )

    return pd.DataFrame.from_records(records)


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


def _safe_crop(image: Image.Image, bbox: list[float]) -> Optional[tuple[Image.Image, tuple[int, int, int, int]]]:
    width, height = image.size
    x, y, w, h = bbox
    left = max(0, int(round(x)))
    top = max(0, int(round(y)))
    right = min(width, int(round(x + w)))
    bottom = min(height, int(round(y + h)))

    if right <= left or bottom <= top:
        return None

    crop = image.crop((left, top, right, bottom))
    return crop, (left, top, right - left, bottom - top)


def build_taco_manifest(
    taco_dir: Path,
    taco_crops_dir: Path,
    default_unmapped_label: Optional[str] = None,
    min_crop_size: int = MIN_TACO_CROP_SIZE,
    min_area_ratio: float = MIN_TACO_AREA_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not taco_dir.exists():
        raise FileNotFoundError(f"TACO directory not found: {taco_dir}")

    annotation_file = _find_taco_annotation_file(taco_dir)
    with annotation_file.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    images = {entry["id"]: entry for entry in payload.get("images", [])}
    categories = {entry["id"]: entry for entry in payload.get("categories", [])}
    image_index = _build_taco_image_index(taco_dir)

    records = []
    mapping_rows = []
    skipped_missing_image = 0
    skipped_invalid_bbox = 0
    skipped_small_crop = 0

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
                "image_id": image_meta.get("id", ""),
                "annotation_id": annotation.get("id", ""),
            }
        )

        if canonical_label is None:
            continue

        image_path = _resolve_taco_image_path(image_meta.get("file_name", ""), image_index)
        if image_path is None:
            skipped_missing_image += 1
            continue

        bbox = annotation.get("bbox") or []
        if len(bbox) != 4:
            skipped_invalid_bbox += 1
            continue

        with Image.open(image_path) as pil_image:
            image = pil_image.convert("RGB")
            crop_result = _safe_crop(image, bbox)
            if crop_result is None:
                skipped_invalid_bbox += 1
                continue

            crop, clamped_bbox = crop_result
            crop_w, crop_h = crop.size
            area_ratio = (crop_w * crop_h) / max(1, image.width * image.height)
            if crop_w < min_crop_size or crop_h < min_crop_size or area_ratio < min_area_ratio:
                skipped_small_crop += 1
                continue

            class_dir = taco_crops_dir / canonical_label
            class_dir.mkdir(parents=True, exist_ok=True)
            crop_name = f"image_{image_meta['id']:07d}_ann_{annotation['id']:07d}.jpg"
            crop_path = class_dir / crop_name
            crop.save(crop_path, quality=95)

        records.append(
            {
                "sample_id": f"taco_{annotation['id']:07d}",
                "dataset": "taco",
                "image_path": str(crop_path.resolve()),
                "source_image_path": str(image_path.resolve()),
                "source_image_id": image_meta.get("id", ""),
                "annotation_id": annotation.get("id", ""),
                "group_id": f"taco:{image_meta.get('id', '')}",
                "original_label": normalize_label(original_label),
                "source_supercategory": normalize_label(supercategory),
                "canonical_label": canonical_label,
                "mapping_reason": mapping_reason,
                "bbox_x": clamped_bbox[0],
                "bbox_y": clamped_bbox[1],
                "bbox_w": clamped_bbox[2],
                "bbox_h": clamped_bbox[3],
                "bbox_area_ratio": round(area_ratio, 6),
            }
        )

    mapping_df = pd.DataFrame.from_records(mapping_rows)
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

    if not records:
        raise RuntimeError(
            "No usable TACO samples were prepared. "
            "Check the annotation file, image paths, and TACO class mapping."
        )

    taco_df = pd.DataFrame.from_records(records)
    taco_df.attrs["skipped_missing_image"] = skipped_missing_image
    taco_df.attrs["skipped_invalid_bbox"] = skipped_invalid_bbox
    taco_df.attrs["skipped_small_crop"] = skipped_small_crop
    return taco_df, mapping_df


def _write_manifest(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _build_summary(
    master_df: pd.DataFrame,
    combined_df: pd.DataFrame,
    trash_to_taco_df: pd.DataFrame,
    taco_to_trash_df: pd.DataFrame,
    combined_to_taco_df: pd.DataFrame,
    taco_df: pd.DataFrame,
) -> dict:
    def label_counts(frame: pd.DataFrame) -> dict[str, int]:
        return {str(label): int(count) for label, count in frame["canonical_label"].value_counts().sort_index().items()}

    def split_counts(frame: pd.DataFrame) -> dict[str, int]:
        return {str(split): int(count) for split, count in frame["split"].value_counts().sort_index().items()}

    summary = {
        "num_total_samples": int(len(master_df)),
        "dataset_counts": {str(dataset): int(count) for dataset, count in master_df["dataset"].value_counts().sort_index().items()},
        "canonical_label_counts": label_counts(master_df),
        "combined_split_counts": split_counts(combined_df),
        "combined_split_label_counts": {
            split: label_counts(frame)
            for split, frame in combined_df.groupby("split")
        },
        "trashnet_to_taco_split_counts": split_counts(trash_to_taco_df),
        "taco_to_trashnet_split_counts": split_counts(taco_to_trash_df),
        "combined_to_taco_split_counts": split_counts(combined_to_taco_df),
        "taco_prepare_skips": {
            "missing_image": int(taco_df.attrs.get("skipped_missing_image", 0)),
            "invalid_bbox": int(taco_df.attrs.get("skipped_invalid_bbox", 0)),
            "small_crop": int(taco_df.attrs.get("skipped_small_crop", 0)),
        },
    }
    return summary


def prepare_data(
    project_root: str | Path,
    trashnet_dir: Optional[str | Path] = None,
    taco_dir: Optional[str | Path] = None,
    default_unmapped_label: Optional[str] = None,
    trashnet_hf_dataset: Optional[str] = None,
    trashnet_hf_split: str = DEFAULT_HF_TRASHNET_SPLIT,
) -> dict[str, Path]:
    paths = default_paths(project_root)
    _ensure_directories(paths)

    resolved_trashnet_dir = resolve_trashnet_dir(
        trashnet_dir if trashnet_dir else paths.trashnet_dir,
        hf_dataset=trashnet_hf_dataset,
        hf_split=trashnet_hf_split,
    )
    resolved_taco_dir = Path(taco_dir).resolve() if taco_dir else paths.taco_dir

    trashnet_df = build_trashnet_manifest(resolved_trashnet_dir)
    taco_df, mapping_df = build_taco_manifest(
        resolved_taco_dir,
        paths.taco_crops_dir,
        default_unmapped_label=default_unmapped_label,
    )

    master_df = pd.concat([trashnet_df, taco_df], ignore_index=True)
    master_df["split"] = ""

    combined_df = master_df.copy()
    combined_df["split"] = assign_group_stratified_splits(combined_df, DEFAULT_SPLIT_RATIOS)

    trash_to_taco_df = build_cross_dataset_manifest(
        master_df,
        train_dataset="trashnet",
        test_dataset="taco",
        train_val_ratios=CROSS_DATASET_TRAIN_VAL_RATIOS,
    )
    taco_to_trash_df = build_cross_dataset_manifest(
        master_df,
        train_dataset="taco",
        test_dataset="trashnet",
        train_val_ratios=CROSS_DATASET_TRAIN_VAL_RATIOS,
    )
    combined_to_taco_df = build_combined_source_to_target_manifest(
        master_df,
        target_dataset="taco",
        extra_datasets=["trashnet"],
        target_ratios=DEFAULT_SPLIT_RATIOS,
        extra_train_val_ratios=CROSS_DATASET_TRAIN_VAL_RATIOS,
    )

    all_samples_path = paths.manifests_dir / "all_samples.csv"
    combined_path = paths.manifests_dir / "combined_70_15_15.csv"
    trash_to_taco_path = paths.manifests_dir / "cross_dataset_trashnet_to_taco.csv"
    taco_to_trash_path = paths.manifests_dir / "cross_dataset_taco_to_trashnet.csv"
    combined_to_taco_path = paths.manifests_dir / "combined_train_trashnet_taco_test_taco.csv"
    mapping_audit_path = paths.manifests_dir / "taco_mapping_audit.csv"
    summary_path = paths.manifests_dir / "preparation_summary.json"

    _write_manifest(master_df.drop(columns=["split"]), all_samples_path)
    _write_manifest(combined_df, combined_path)
    _write_manifest(trash_to_taco_df, trash_to_taco_path)
    _write_manifest(taco_to_trash_df, taco_to_trash_path)
    _write_manifest(combined_to_taco_df, combined_to_taco_path)
    if not mapping_df.empty:
        _write_manifest(mapping_df, mapping_audit_path)

    summary = _build_summary(
        master_df,
        combined_df,
        trash_to_taco_df,
        taco_to_trash_df,
        combined_to_taco_df,
        taco_df,
    )
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return {
        "all_samples": all_samples_path,
        "combined": combined_path,
        "trashnet_to_taco": trash_to_taco_path,
        "taco_to_trashnet": taco_to_trash_path,
        "combined_to_taco": combined_to_taco_path,
        "mapping_audit": mapping_audit_path,
        "summary": summary_path,
    }
