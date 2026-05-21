from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def random_split_indices(
    df: pd.DataFrame,
    labels: pd.Series,
    *,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    return train_test_split(
        np.arange(len(df)),
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )


def grouped_split_indices(
    df: pd.DataFrame,
    labels: pd.Series,
    groups: pd.Series,
    *,
    n_splits: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    return next(splitter.split(df, labels, groups))
