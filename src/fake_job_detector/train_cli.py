from __future__ import annotations

import argparse
import json
from pathlib import Path

from .artifacts import save_metrics, save_model
from .config import (
    TrainingConfig,
    VALID_MODEL_VARIANTS,
    VALID_SPLIT_STRATEGIES,
)
from .data import load_dataset, resolve_dataset_path
from .evaluation import evaluate_model
from .grouping import build_template_groups
from .model import FraudEnsembleModel, create_model
from .split import grouped_split_indices, random_split_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a baseline fake job posting classifier."
    )
    parser.add_argument(
        "--data",
        default=str(TrainingConfig().data_path),
        help="Path to the Kaggle CSV file.",
    )
    parser.add_argument(
        "--target",
        default=TrainingConfig().target_column,
        help="Name of the target column.",
    )
    parser.add_argument(
        "--kaggle-dataset",
        default=TrainingConfig().kaggle_dataset,
        help="Kaggle dataset handle used when the local CSV is missing.",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=str(TrainingConfig().artifacts_dir),
        help="Directory where the trained model and metrics will be saved.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=TrainingConfig().test_size,
        help="Fraction of data reserved for evaluation.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=TrainingConfig().random_state,
        help="Random seed for reproducible splits.",
    )
    parser.add_argument(
        "--model-variant",
        choices=VALID_MODEL_VARIANTS,
        default="text_embedding_plus_structured_catboost",
        help="Model family to train. Defaults to the strongest grouped-split variant measured so far.",
    )
    parser.add_argument(
        "--split-strategy",
        choices=VALID_SPLIT_STRATEGIES,
        default="grouped_template",
        help="Evaluation split protocol. Defaults to grouped_template to avoid template leakage.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        data_path=Path(args.data),
        kaggle_dataset=args.kaggle_dataset,
        target_column=args.target,
        artifacts_dir=Path(args.artifacts_dir),
        test_size=args.test_size,
        random_state=args.random_state,
    )


def run_training(
    config: TrainingConfig, *, model_variant: str, split_strategy: str
) -> dict:
    dataset_path = resolve_dataset_path(config)
    df = load_dataset(dataset_path)
    if config.target_column not in df.columns:
        available_columns = ", ".join(df.columns.tolist())
        raise ValueError(
            f"Target column '{config.target_column}' not found. Available columns: {available_columns}"
        )

    labels = df[config.target_column].fillna(0).astype(int)
    if split_strategy == "grouped_template":
        groups = build_template_groups(df, config)
        train_idx, test_idx = grouped_split_indices(
            df,
            labels,
            groups,
            n_splits=config.benchmark_group_splits,
            random_state=config.random_state,
        )
        split_metadata = {
            "split_strategy": "grouped_template",
            "groups_train": int(groups.iloc[train_idx].nunique()),
            "groups_test": int(groups.iloc[test_idx].nunique()),
        }
    else:
        train_idx, test_idx = random_split_indices(
            df,
            labels,
            test_size=config.test_size,
            random_state=config.random_state,
        )
        split_metadata = {
            "split_strategy": "random",
        }

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()
    y_train = labels.iloc[train_idx]
    y_test = labels.iloc[test_idx]
    model = create_model(model_variant, config)
    if model_variant == "ensemble" and isinstance(model, FraudEnsembleModel):
        if split_strategy == "grouped_template":
            model.fit(train_df, y_train, groups=build_template_groups(train_df, config))
        else:
            model.fit(train_df, y_train)
    else:
        model.fit(train_df, y_train)

    metadata = _build_metadata(
        model=model,
        model_variant=model_variant,
        dataset_path=dataset_path,
        rows_total=len(df),
        rows_train=len(train_df),
        rows_test=len(test_df),
        positive_rate_total=float(labels.mean()),
        config=config,
        split_metadata=split_metadata,
    )

    metrics = evaluate_model(model, test_df, y_test)

    model_path = config.artifacts_dir / "model.joblib"
    metrics_path = config.artifacts_dir / "metrics.json"

    save_model(model, model_path)
    save_metrics({"metadata": metadata, "metrics": metrics}, metrics_path)

    return {
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "metrics": metrics,
    }


def main() -> None:
    args = parse_args()
    config = build_config(args)
    result = run_training(
        config,
        model_variant=args.model_variant,
        split_strategy=args.split_strategy,
    )

    print(f"Model saved to: {result['model_path']}")
    print(f"Metrics saved to: {result['metrics_path']}")
    print("Evaluation summary:")
    print(
        json.dumps(
            {
                key: round(result["metrics"][key], 4)
                for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
            },
            indent=2,
        )
    )


def _build_metadata(
    *,
    model: object,
    model_variant: str,
    dataset_path: Path,
    rows_total: int,
    rows_train: int,
    rows_test: int,
    positive_rate_total: float,
    config: TrainingConfig,
    split_metadata: dict[str, object],
) -> dict[str, object]:
    metadata: dict[str, object] = {
        "rows_total": int(rows_total),
        "rows_train": int(rows_train),
        "rows_test": int(rows_test),
        "dataset_path": str(dataset_path),
        "positive_rate_total": positive_rate_total,
        "model_variant": model_variant,
        "text_columns_used": [col for col in config.text_columns],
        **split_metadata,
    }

    if hasattr(model, "metadata"):
        metadata.update(getattr(model, "metadata"))

    if isinstance(model, FraudEnsembleModel):
        metadata["ensemble_rule"] = (
            "stacked logistic regression over text_probability and structured_probability"
        )
        metadata["text_categorical_columns_used"] = model.text_metadata["categorical_columns"]
        metadata["text_numeric_columns_used"] = model.text_metadata["numeric_columns"]
        metadata["structured_categorical_columns_used"] = model.structured_metadata[
            "categorical_columns"
        ]
        metadata["structured_numeric_columns_used"] = model.structured_metadata[
            "numeric_columns"
        ]

    return metadata


if __name__ == "__main__":
    main()
