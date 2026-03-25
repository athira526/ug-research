from __future__ import annotations

from collections import defaultdict
from typing import Dict

import numpy as np
import pandas as pd


def _validate_ratios(ratios: Dict[str, float]) -> Dict[str, float]:
    total = sum(ratios.values())
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}")
    return dict(ratios)


def assign_group_stratified_splits(
    df: pd.DataFrame,
    ratios: Dict[str, float],
    label_col: str = "canonical_label",
    group_col: str = "group_id",
    seed: int = 42,
) -> pd.Series:
    if df.empty:
        return pd.Series(dtype="object")

    ratios = _validate_ratios(ratios)
    split_names = list(ratios.keys())
    rng = np.random.default_rng(seed)

    label_names = sorted(df[label_col].unique().tolist())
    total_size = len(df)
    label_totals = df[label_col].value_counts().to_dict()
    target_split_sizes = {
        split: total_size * ratio for split, ratio in ratios.items()
    }
    target_label_sizes = {
        split: {label: label_totals.get(label, 0) * ratio for label in label_names}
        for split, ratio in ratios.items()
    }

    group_table = (
        df.groupby([group_col, label_col]).size().unstack(fill_value=0)
        .reindex(columns=label_names, fill_value=0)
    )
    group_sizes = group_table.sum(axis=1)

    group_order = list(group_table.index)
    rng.shuffle(group_order)
    group_order.sort(key=lambda group_id: group_sizes[group_id], reverse=True)

    split_sample_counts = {split: 0 for split in split_names}
    split_label_counts = {
        split: defaultdict(int) for split in split_names
    }
    group_assignments = {}

    def score_assignment(split_name: str, group_counts: pd.Series) -> tuple[float, float, float, str]:
        projected_size = split_sample_counts[split_name] + int(group_counts.sum())
        size_target = max(target_split_sizes[split_name], 1.0)
        size_fill = projected_size / size_target

        label_fill_values = []
        matched_need = 0.0
        for label in label_names:
            count = int(group_counts[label])
            if count <= 0:
                continue

            label_target = max(target_label_sizes[split_name][label], 1.0)
            projected_label = split_label_counts[split_name][label] + count
            label_fill_values.append(projected_label / label_target)

            remaining_need = max(
                target_label_sizes[split_name][label] - split_label_counts[split_name][label],
                0.0,
            )
            matched_need += min(count, remaining_need) / label_target

        mean_label_fill = float(np.mean(label_fill_values)) if label_fill_values else size_fill
        overflow_penalty = max(size_fill - 1.0, 0.0)

        # Prefer the split that is currently least filled overall and for the
        # labels carried by this group, while rewarding placements that satisfy
        # outstanding label demand.
        primary_score = (0.45 * size_fill) + (0.55 * mean_label_fill) - (0.20 * matched_need)
        return (primary_score, overflow_penalty, size_fill, split_name)

    for group_id in group_order:
        group_counts = group_table.loc[group_id]
        best_split = min(
            split_names,
            key=lambda split_name: score_assignment(split_name, group_counts),
        )
        group_assignments[group_id] = best_split
        split_sample_counts[best_split] += int(group_counts.sum())
        for label in label_names:
            split_label_counts[best_split][label] += int(group_counts[label])

    return df[group_col].map(group_assignments)


def build_cross_dataset_manifest(
    df: pd.DataFrame,
    train_dataset: str,
    test_dataset: str,
    train_val_ratios: Dict[str, float],
    label_col: str = "canonical_label",
    group_col: str = "group_id",
    seed: int = 42,
) -> pd.DataFrame:
    ratios = _validate_ratios(train_val_ratios)
    source_df = df[df["dataset"] == train_dataset].copy()
    target_df = df[df["dataset"] == test_dataset].copy()

    if source_df.empty:
        raise ValueError(f"No samples found for training dataset {train_dataset!r}")
    if target_df.empty:
        raise ValueError(f"No samples found for test dataset {test_dataset!r}")

    source_df["split"] = assign_group_stratified_splits(
        source_df,
        ratios=ratios,
        label_col=label_col,
        group_col=group_col,
        seed=seed,
    )
    target_df["split"] = "test"
    return pd.concat([source_df, target_df], ignore_index=True)


def build_combined_source_to_target_manifest(
    df: pd.DataFrame,
    target_dataset: str,
    extra_datasets: list[str],
    target_ratios: Dict[str, float],
    extra_train_val_ratios: Dict[str, float],
    label_col: str = "canonical_label",
    group_col: str = "group_id",
    seed: int = 42,
) -> pd.DataFrame:
    target_df = df[df["dataset"] == target_dataset].copy()
    extra_df = df[df["dataset"].isin(extra_datasets)].copy()

    if target_df.empty:
        raise ValueError(f"No samples found for target dataset {target_dataset!r}")
    if extra_df.empty:
        raise ValueError(f"No samples found for extra datasets {extra_datasets!r}")

    target_df["split"] = assign_group_stratified_splits(
        target_df,
        ratios=_validate_ratios(target_ratios),
        label_col=label_col,
        group_col=group_col,
        seed=seed,
    )
    extra_df["split"] = assign_group_stratified_splits(
        extra_df,
        ratios=_validate_ratios(extra_train_val_ratios),
        label_col=label_col,
        group_col=group_col,
        seed=seed,
    )

    keep_target = target_df[target_df["split"].isin(["train", "val", "test"])].copy()
    keep_extra = extra_df[extra_df["split"].isin(["train", "val"])].copy()
    return pd.concat([keep_extra, keep_target], ignore_index=True)
