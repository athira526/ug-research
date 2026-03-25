from __future__ import annotations

import re
from typing import Optional

from .config import CANONICAL_CLASSES

TRASHNET_CLASS_MAP = {
    "cardboard": "cardboard",
    "glass": "glass",
    "metal": "metal",
    "paper": "paper",
    "plastic": "plastic",
    "trash": "trash",
    "garbage": "trash",
}

TACO_EXACT_MAP = {
    "aerosol": "metal",
    "aluminium blister pack": "metal",
    "aluminium foil": "metal",
    "battery": "trash",
    "blister pack": "plastic",
    "broken glass": "glass",
    "carded blister pack": "plastic",
    "cigarette": "trash",
    "corrugated carton": "cardboard",
    "disposable food container": "plastic",
    "drink can": "metal",
    "egg carton": "cardboard",
    "food can": "metal",
    "food carton": "cardboard",
    "food waste": "trash",
    "glass bottle": "glass",
    "glass jar": "glass",
    "magazine paper": "paper",
    "meal carton": "cardboard",
    "metal bottle cap": "metal",
    "metal lid": "metal",
    "napkin": "paper",
    "newspaper": "paper",
    "normal paper": "paper",
    "paper bag": "paper",
    "paper cup": "paper",
    "paper straw": "paper",
    "paper": "paper",
    "plastic bag": "plastic",
    "plastic bottle": "plastic",
    "plastic bottle cap": "plastic",
    "plastic container": "plastic",
    "plastic cup": "plastic",
    "plastic film": "plastic",
    "plastic gloves": "plastic",
    "plastic lid": "plastic",
    "plastic straw": "plastic",
    "polypropylene bag": "plastic",
    "pop tab": "metal",
    "rope and strings": "trash",
    "scrap metal": "metal",
    "shoe": "trash",
    "single-use carrier bag": "plastic",
    "styrofoam piece": "plastic",
    "tissue": "paper",
    "toilet tube": "cardboard",
    "tupperware": "plastic",
    "unlabeled litter": "trash",
    "wrapping paper": "paper",
}

TACO_KEYWORD_RULES = (
    ("glass", ("glass", "jar")),
    ("metal", ("metal", "aluminium", "aluminum", "foil", "can", "aerosol", "pop tab")),
    ("cardboard", ("cardboard", "carton", "toilet tube")),
    ("paper", ("paper", "newspaper", "magazine", "receipt", "tissue", "napkin")),
    ("plastic", ("plastic", "styrofoam", "foam", "wrapper", "film", "sachet", "bag", "bottle", "straw")),
    ("trash", ("cigarette", "battery", "food waste", "organic", "rope", "string", "rubber", "cloth", "shoe")),
)


def normalize_label(label: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", " ", str(label).strip().lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def map_trashnet_label(label: str) -> Optional[str]:
    normalized = normalize_label(label)
    return TRASHNET_CLASS_MAP.get(normalized)


def map_taco_category(
    category_name: str,
    supercategory: Optional[str] = None,
    default_unmapped_label: Optional[str] = None,
) -> tuple[Optional[str], str]:
    normalized = normalize_label(category_name)
    normalized_super = normalize_label(supercategory or "")

    if normalized in TACO_EXACT_MAP:
        return TACO_EXACT_MAP[normalized], "exact"

    for canonical_label, keywords in TACO_KEYWORD_RULES:
        if any(keyword in normalized for keyword in keywords):
            return canonical_label, "keyword"

    for canonical_label, keywords in TACO_KEYWORD_RULES:
        if any(keyword in normalized_super for keyword in keywords):
            return canonical_label, "supercategory"

    if default_unmapped_label is not None:
        if default_unmapped_label not in CANONICAL_CLASSES:
            raise ValueError(
                f"default_unmapped_label must be one of {CANONICAL_CLASSES}, got {default_unmapped_label!r}"
            )
        return default_unmapped_label, "fallback"

    return None, "unmapped"
