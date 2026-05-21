from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fake_job_detector.config import TrainingConfig
from src.fake_job_detector.data import load_dataset, resolve_dataset_path
from src.fake_job_detector.evaluation import evaluate_model
from src.fake_job_detector.grouping import build_template_groups
from src.fake_job_detector.model import FraudEnsembleModel, create_model
from src.fake_job_detector.split import grouped_split_indices, random_split_indices


MODEL_VARIANTS = [
    "structured_only",
    "structured_logreg_calibrated",
    "structured_catboost",
    "text_embedding_logreg",
    "text_embedding_plus_structured_catboost",
]


def main() -> None:
    config = TrainingConfig()
    dataset_path = resolve_dataset_path(config)
    df = load_dataset(dataset_path)
    labels = df[config.target_column].fillna(0).astype(int)
    groups = build_template_groups(df, config)

    split_specs = [
        (
            "grouped_template",
            *grouped_split_indices(
                df,
                labels,
                groups,
                n_splits=config.benchmark_group_splits,
                random_state=config.random_state,
            ),
            groups,
        ),
        (
            "random",
            *random_split_indices(
                df,
                labels,
                test_size=config.test_size,
                random_state=config.random_state,
            ),
            None,
        ),
    ]

    results: list[dict[str, object]] = []
    for split_name, train_idx, test_idx, split_groups in split_specs:
        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()
        y_train = labels.iloc[train_idx]
        y_test = labels.iloc[test_idx]

        for model_name in MODEL_VARIANTS:
            try:
                model = create_model(model_name, config)
                model.fit(train_df, y_train)
                metrics = evaluate_model(model, test_df, y_test)
                result = {
                    "split": split_name,
                    "model": model_name,
                    "rows_train": int(len(train_df)),
                    "rows_test": int(len(test_df)),
                    "accuracy": round(metrics["accuracy"], 4),
                    "precision": round(metrics["precision"], 4),
                    "recall": round(metrics["recall"], 4),
                    "f1": round(metrics["f1"], 4),
                    "roc_auc": round(metrics["roc_auc"], 4),
                    "pr_auc": round(metrics["pr_auc"], 4),
                    "top_50_precision": round(metrics.get("top_50_precision", 0.0), 4),
                    "top_100_precision": round(metrics.get("top_100_precision", 0.0), 4),
                    "top_200_precision": round(metrics.get("top_200_precision", 0.0), 4),
                    "top_500_precision": round(metrics.get("top_500_precision", 0.0), 4),
                    "confusion_matrix": metrics["confusion_matrix"],
                }
                if split_groups is not None:
                    result["groups_train"] = int(split_groups.iloc[train_idx].nunique())
                    result["groups_test"] = int(split_groups.iloc[test_idx].nunique())
            except Exception as exc:  # pragma: no cover - benchmark robustness
                result = {
                    "split": split_name,
                    "model": model_name,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            results.append(result)

        ensemble = FraudEnsembleModel(config)
        ensemble_name = "ensemble"
        try:
            if split_groups is not None:
                ensemble.fit(train_df, y_train, groups=split_groups.iloc[train_idx])
            else:
                ensemble.fit(train_df, y_train)
            metrics = evaluate_model(ensemble, test_df, y_test)
            result = {
                "split": split_name,
                "model": ensemble_name,
                "rows_train": int(len(train_df)),
                "rows_test": int(len(test_df)),
                "accuracy": round(metrics["accuracy"], 4),
                "precision": round(metrics["precision"], 4),
                "recall": round(metrics["recall"], 4),
                "f1": round(metrics["f1"], 4),
                "roc_auc": round(metrics["roc_auc"], 4),
                "pr_auc": round(metrics["pr_auc"], 4),
                "top_50_precision": round(metrics.get("top_50_precision", 0.0), 4),
                "top_100_precision": round(metrics.get("top_100_precision", 0.0), 4),
                "top_200_precision": round(metrics.get("top_200_precision", 0.0), 4),
                "top_500_precision": round(metrics.get("top_500_precision", 0.0), 4),
                "confusion_matrix": metrics["confusion_matrix"],
            }
            if split_groups is not None:
                result["groups_train"] = int(split_groups.iloc[train_idx].nunique())
                result["groups_test"] = int(split_groups.iloc[test_idx].nunique())
        except Exception as exc:  # pragma: no cover - benchmark robustness
            result = {
                "split": split_name,
                "model": ensemble_name,
                "error": f"{type(exc).__name__}: {exc}",
            }
        results.append(result)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
