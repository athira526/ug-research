from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    from sklearn.ensemble import HistGradientBoostingRegressor


@dataclass
class PriorityArtifacts:
    model: object
    feature_columns: list[str]


def _bootstrap_target(df: pd.DataFrame) -> pd.Series:
    return (
        0.45 * df["confidence"].astype(float)
        + 0.35 * df["estimated_fill_level"].astype(float)
        + 0.20 * np.clip(df["estimated_weight_kg"].astype(float) / 5.0, 0.0, 1.0)
    )


def train_priority_model(df: pd.DataFrame) -> PriorityArtifacts:
    feature_columns = [
        "confidence",
        "estimated_fill_level",
        "estimated_weight_kg",
        "predicted_label",
    ]
    features = df[feature_columns].copy()
    target = df["priority_target"] if "priority_target" in df.columns else _bootstrap_target(df)

    numeric_features = ["confidence", "estimated_fill_level", "estimated_weight_kg"]
    categorical_features = ["predicted_label"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    if HAS_XGBOOST:
        model = XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
        )
    else:
        model = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
        )

    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
    pipeline.fit(features, target)
    return PriorityArtifacts(model=pipeline, feature_columns=feature_columns)


def score_priorities(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    artifacts = train_priority_model(df)
    scored = df.copy()
    scored["priority_score"] = artifacts.model.predict(scored[artifacts.feature_columns]).astype(float)
    return scored.sort_values(by=["priority_score", "confidence"], ascending=[False, False]).reset_index(drop=True)
