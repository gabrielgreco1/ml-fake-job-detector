from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import TrainingConfig


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Put the Kaggle CSV there and run again."
        )
    return pd.read_csv(path)


def resolve_dataset_path(config: TrainingConfig) -> Path:
    if config.data_path.exists():
        return config.data_path

    downloaded_csv = try_download_from_kaggle(config)
    if downloaded_csv is not None:
        return downloaded_csv

    raise FileNotFoundError(
        "Dataset not found locally and automatic Kaggle download is unavailable. "
        "Install dependencies and ensure network/auth are available, or place the CSV at "
        f"{config.data_path}."
    )


def try_download_from_kaggle(config: TrainingConfig) -> Path | None:
    try:
        import kagglehub
    except ModuleNotFoundError:
        return None

    download_dir = Path(kagglehub.dataset_download(config.kaggle_dataset))
    csv_files = sorted(download_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"Kaggle dataset downloaded to {download_dir}, but no CSV file was found."
        )

    chosen_file = csv_files[0]
    config.data_path.parent.mkdir(parents=True, exist_ok=True)
    if not config.data_path.exists():
        config.data_path.write_bytes(chosen_file.read_bytes())
    return config.data_path
