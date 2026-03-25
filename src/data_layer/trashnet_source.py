from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from .config import CANONICAL_CLASSES, IMAGE_SUFFIXES
from .taxonomy import map_trashnet_label, normalize_label

DEFAULT_HF_TRASHNET_DATASET = "garythung/trashnet"
DEFAULT_HF_TRASHNET_SPLIT = "train"


def _infer_project_cache_root(output_path: Path) -> Path:
    for parent in [output_path, *output_path.parents]:
        if (parent / "src").exists() and (parent / "data").exists():
            return parent / ".hf_cache"
    return output_path.parent / ".hf_cache"


def _iter_candidate_class_dirs(root: Path) -> list[Path]:
    return [
        path
        for path in root.rglob("*")
        if path.is_dir() and map_trashnet_label(path.name) is not None
    ]


def trashnet_dir_has_images(trashnet_dir: Path) -> bool:
    if not trashnet_dir.exists():
        return False

    for class_dir in _iter_candidate_class_dirs(trashnet_dir):
        for image_path in class_dir.iterdir():
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
                return True
    return False


def trashnet_hf_export_complete(export_dir: Path) -> bool:
    metadata_path = export_dir / "_hf_export.json"
    if not metadata_path.exists():
        return False

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    expected = set(CANONICAL_CLASSES)
    available = {
        path.name
        for path in export_dir.iterdir()
        if path.is_dir() and map_trashnet_label(path.name) is not None
    }
    if expected != available:
        return False

    return int(metadata.get("num_exported", 0)) > 0


def export_trashnet_from_hf(
    output_dir: str | Path,
    dataset_id: str = DEFAULT_HF_TRASHNET_DATASET,
    split: str = DEFAULT_HF_TRASHNET_SPLIT,
) -> Path:
    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    cache_root = _infer_project_cache_root(output_path)
    hub_cache = cache_root / "hub"
    datasets_cache = cache_root / "datasets"
    cache_root.mkdir(parents=True, exist_ok=True)
    hub_cache.mkdir(parents=True, exist_ok=True)
    datasets_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_root)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_cache)

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The `datasets` package is required for direct TrashNet loading. "
            "Install it with `pip install datasets`."
        ) from exc

    if trashnet_hf_export_complete(output_path):
        return output_path

    split_ds = load_dataset(
        dataset_id,
        split=split,
        cache_dir=str(datasets_cache),
    )
    label_feature = split_ds.features.get("label")
    label_names = getattr(label_feature, "names", None)
    if not label_names:
        raise RuntimeError(
            f"Dataset {dataset_id} split {split!r} does not expose label names."
        )

    exported = 0
    for index, sample in enumerate(split_ds):
        image = sample.get("image")
        label_index = sample.get("label")
        if image is None or label_index is None:
            continue

        raw_label = label_names[int(label_index)]
        canonical_label = map_trashnet_label(raw_label)
        if canonical_label is None:
            canonical_label = map_trashnet_label(normalize_label(raw_label))
        if canonical_label is None:
            continue

        class_dir = output_path / canonical_label
        class_dir.mkdir(parents=True, exist_ok=True)
        image_path = class_dir / f"hf_{split}_{index:06d}.jpg"
        image.convert("RGB").save(image_path, quality=95)
        exported += 1

    if exported == 0:
        raise RuntimeError(
            f"No TrashNet images were exported from dataset {dataset_id} split {split!r}."
        )

    metadata = {
        "dataset_id": dataset_id,
        "split": split,
        "num_exported": exported,
    }
    (output_path / "_hf_export.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return output_path


def resolve_trashnet_dir(
    trashnet_dir: str | Path,
    hf_dataset: Optional[str] = None,
    hf_split: str = DEFAULT_HF_TRASHNET_SPLIT,
) -> Path:
    resolved = Path(trashnet_dir).resolve()
    if trashnet_dir_has_images(resolved):
        return resolved

    if hf_dataset:
        export_root = resolved / "_hf_export"
        return export_trashnet_from_hf(
            output_dir=export_root,
            dataset_id=hf_dataset,
            split=hf_split,
        )

    raise FileNotFoundError(
        f"TrashNet directory is empty or missing images: {resolved}. "
        f"Provide local class folders or set a Hugging Face dataset id such as "
        f"{DEFAULT_HF_TRASHNET_DATASET!r}."
    )
