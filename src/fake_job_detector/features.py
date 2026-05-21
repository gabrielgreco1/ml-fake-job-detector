from __future__ import annotations

import pandas as pd

from .config import TrainingConfig
from .structured_features import add_salary_features


def build_feature_frame(
    df: pd.DataFrame, config: TrainingConfig
) -> tuple[pd.DataFrame, list[str], list[str]]:
    feature_df = df.copy()

    text_columns = [col for col in config.text_columns if col in feature_df.columns]
    categorical_columns = [
        col for col in config.categorical_columns if col in feature_df.columns
    ]

    if not text_columns:
        raise ValueError("No expected text columns were found in the dataset.")

    feature_df["combined_text"] = combine_text_columns(feature_df, text_columns)
    feature_df = add_salary_features(feature_df)

    numeric_columns = [col for col in config.numeric_columns if col in feature_df.columns]

    for column in numeric_columns:
        feature_df[column] = pd.to_numeric(feature_df[column], errors="coerce")

    selected_columns = ["combined_text", *categorical_columns, *numeric_columns]
    return feature_df[selected_columns], categorical_columns, numeric_columns


def combine_text_columns(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    return (
        df[columns]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
