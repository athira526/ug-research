from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import CLASS_TO_INDEX, DEFAULT_IMAGE_SIZE


def build_transforms(image_size: int = DEFAULT_IMAGE_SIZE) -> tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return train_transform, eval_transform


class ManifestImageDataset(Dataset):
    def __init__(
        self,
        manifest: str | Path | pd.DataFrame,
        split: Optional[str] = None,
        datasets: Optional[Iterable[str]] = None,
        transform=None,
        return_metadata: bool = False,
    ) -> None:
        if isinstance(manifest, pd.DataFrame):
            frame = manifest.copy()
        else:
            frame = pd.read_csv(manifest)

        if split is not None:
            if "split" not in frame.columns:
                raise ValueError("Manifest must contain a 'split' column when split filtering is requested.")
            frame = frame[frame["split"] == split]

        if datasets is not None:
            dataset_set = {item.lower() for item in datasets}
            frame = frame[frame["dataset"].str.lower().isin(dataset_set)]

        if frame.empty:
            raise ValueError("No samples remain after filtering the manifest.")

        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        self.return_metadata = return_metadata

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image_path = Path(row["image_path"])
        with Image.open(image_path) as pil_image:
            image = pil_image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        label = CLASS_TO_INDEX[row["canonical_label"]]

        if not self.return_metadata:
            return image, label

        metadata = {
            "sample_id": row["sample_id"],
            "dataset": row["dataset"],
            "canonical_label": row["canonical_label"],
            "image_path": row["image_path"],
            "source_image_path": row.get("source_image_path", ""),
        }
        return image, label, metadata


def create_dataloaders(
    manifest_path: str | Path,
    batch_size: int = 32,
    num_workers: int = 0,
    image_size: int = DEFAULT_IMAGE_SIZE,
    return_metadata_splits: Optional[Iterable[str]] = None,
) -> dict[str, DataLoader]:
    metadata_splits = {split.lower() for split in (return_metadata_splits or [])}
    train_transform, eval_transform = build_transforms(image_size=image_size)

    train_dataset = ManifestImageDataset(
        manifest_path,
        split="train",
        transform=train_transform,
        return_metadata="train" in metadata_splits,
    )
    val_dataset = ManifestImageDataset(
        manifest_path,
        split="val",
        transform=eval_transform,
        return_metadata="val" in metadata_splits,
    )
    test_dataset = ManifestImageDataset(
        manifest_path,
        split="test",
        transform=eval_transform,
        return_metadata="test" in metadata_splits,
    )

    return {
        "train": DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=torch.cuda.is_available()),
        "val": DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available()),
        "test": DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available()),
    }
