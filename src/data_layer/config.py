from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

CANONICAL_CLASSES = (
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
)

CLASS_TO_INDEX = {label: idx for idx, label in enumerate(CANONICAL_CLASSES)}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

CROSS_DATASET_TRAIN_VAL_RATIOS = {
    "train": 0.85,
    "val": 0.15,
}

DEFAULT_IMAGE_SIZE = 224
MIN_TACO_CROP_SIZE = 24
MIN_TACO_AREA_RATIO = 0.001


@dataclass(frozen=True)
class ProjectPaths:
    project_root: Path
    data_dir: Path
    raw_dir: Path
    trashnet_dir: Path
    taco_dir: Path
    processed_dir: Path
    manifests_dir: Path
    taco_crops_dir: Path


def default_paths(project_root: str | Path) -> ProjectPaths:
    root = Path(project_root).resolve()
    data_dir = root / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    manifests_dir = processed_dir / "manifests"
    taco_crops_dir = processed_dir / "taco_crops"
    return ProjectPaths(
        project_root=root,
        data_dir=data_dir,
        raw_dir=raw_dir,
        trashnet_dir=raw_dir / "trashnet",
        taco_dir=raw_dir / "taco",
        processed_dir=processed_dir,
        manifests_dir=manifests_dir,
        taco_crops_dir=taco_crops_dir,
    )
