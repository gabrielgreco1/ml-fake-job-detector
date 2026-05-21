"""Threshold and PR-curve report for the production model variant.

Trains the production variant on the same grouped split used elsewhere in the
project, sweeps a fine grid of thresholds, and reports operating points that
matter for the actual moderation workflow:

- Best threshold for F1, F0.5 (precision-favored) and F2 (recall-favored).
- Threshold required to achieve precision targets 0.6 / 0.7 / 0.8 / 0.9.
- Precision/recall broken down by group (template) cluster size — anúncios em
  templates únicos vs. templates repetidos (>=3 ocorrências no holdout) costumam
  ter dinâmicas de erro diferentes.
- Top-K precision at 50/100/200/500.

Output: artifacts/reports/threshold_report.json + human-readable stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fake_job_detector.config import TrainingConfig
from src.fake_job_detector.data import load_dataset, resolve_dataset_path
from src.fake_job_detector.grouping import build_template_groups
from src.fake_job_detector.model import create_model
from src.fake_job_detector.split import grouped_split_indices

OUTPUT_PATH = PROJECT_ROOT / "artifacts" / "reports" / "threshold_report.json"
DEFAULT_MODEL_VARIANT = "text_embedding_plus_structured_catboost"

THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.025), 4).tolist()
PRECISION_TARGETS = [0.60, 0.70, 0.80, 0.90]
TOPK_VALUES = [50, 100, 200, 500]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-variant",
        default=DEFAULT_MODEL_VARIANT,
        help=(
            "Model variant to evaluate. Defaults to the production hybrid "
            "CatBoost model; pass "
            "'text_embedding_plus_structured_catboost_plus_reranker' to also "
            "include the cross-encoder stage 2."
        ),
    )
    parser.add_argument(
        "--output",
        default=str(OUTPUT_PATH),
        help="Where to write the JSON report.",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    model_variant = args.model_variant

    config = TrainingConfig()
    dataset_path = resolve_dataset_path(config)
    df = load_dataset(dataset_path)
    labels = df[config.target_column].fillna(0).astype(int)
    groups = build_template_groups(df, config)

    train_idx, test_idx = grouped_split_indices(
        df,
        labels,
        groups,
        n_splits=config.benchmark_group_splits,
        random_state=config.random_state,
    )

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()
    y_train = labels.iloc[train_idx]
    y_test = labels.iloc[test_idx].reset_index(drop=True).to_numpy()
    test_groups = groups.iloc[test_idx].reset_index(drop=True)

    print(f"Training {model_variant} on {len(train_df)} rows ...")
    model = create_model(model_variant, config)
    model.fit(train_df, y_train)
    probabilities = model.predict_proba(test_df)[:, 1]

    sweep = _threshold_sweep(y_test, probabilities, THRESHOLD_GRID)
    best_by_metric = _best_thresholds(sweep)
    precision_targets = _precision_target_thresholds(
        y_test, probabilities, PRECISION_TARGETS
    )
    pr_curve = _precision_recall_curve_summary(y_test, probabilities)
    cluster_breakdown = _per_cluster_size_breakdown(
        y_test, probabilities, test_groups, best_by_metric["f1"]["threshold"]
    )
    topk = {
        f"top_{k}_precision": round(_precision_at_k(y_test, probabilities, k), 4)
        for k in TOPK_VALUES
    }

    report = {
        "model_variant": model_variant,
        "split_strategy": "grouped_template",
        "rows_test": int(len(test_df)),
        "frauds_in_test": int(y_test.sum()),
        "positive_rate_test": round(float(y_test.mean()), 6),
        "topk_precision": topk,
        "best_thresholds": best_by_metric,
        "precision_target_thresholds": precision_targets,
        "pr_curve_summary": pr_curve,
        "cluster_size_breakdown": cluster_breakdown,
        "threshold_sweep": sweep,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    _print_human_summary(report)
    print(f"\nFull report saved to: {output_path}")


def _threshold_sweep(
    y_true: np.ndarray, scores: np.ndarray, thresholds: list[float]
) -> list[dict]:
    rows = []
    for threshold in thresholds:
        predictions = (scores >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).ravel()
        rows.append(
            {
                "threshold": threshold,
                "precision": round(
                    precision_score(y_true, predictions, zero_division=0), 4
                ),
                "recall": round(
                    recall_score(y_true, predictions, zero_division=0), 4
                ),
                "f1": round(f1_score(y_true, predictions, zero_division=0), 4),
                "f0_5": round(
                    fbeta_score(y_true, predictions, beta=0.5, zero_division=0), 4
                ),
                "f2": round(
                    fbeta_score(y_true, predictions, beta=2.0, zero_division=0), 4
                ),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "positive_predictions": int(predictions.sum()),
            }
        )
    return rows


def _best_thresholds(sweep: list[dict]) -> dict[str, dict]:
    def best_for(metric: str) -> dict:
        return max(sweep, key=lambda row: (row[metric], row["recall"]))

    return {
        "f1": best_for("f1"),
        "f0_5": best_for("f0_5"),
        "f2": best_for("f2"),
    }


def _precision_target_thresholds(
    y_true: np.ndarray, scores: np.ndarray, targets: list[float]
) -> list[dict]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    out: list[dict] = []
    for target in targets:
        idx = np.where(precisions[:-1] >= target)[0]
        if len(idx) == 0:
            out.append(
                {
                    "precision_target": target,
                    "threshold": None,
                    "precision_achieved": None,
                    "recall_at_threshold": None,
                    "note": "no threshold achieves this precision",
                }
            )
            continue
        chosen = int(idx[np.argmax(recalls[idx])])
        out.append(
            {
                "precision_target": target,
                "threshold": float(round(thresholds[chosen], 4)),
                "precision_achieved": float(round(precisions[chosen], 4)),
                "recall_at_threshold": float(round(recalls[chosen], 4)),
            }
        )
    return out


def _precision_recall_curve_summary(
    y_true: np.ndarray, scores: np.ndarray, n_points: int = 25
) -> list[dict]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    n = len(thresholds)
    if n == 0:
        return []
    step = max(1, n // n_points)
    sampled = list(range(0, n, step))
    if sampled[-1] != n - 1:
        sampled.append(n - 1)
    return [
        {
            "threshold": float(round(thresholds[i], 4)),
            "precision": float(round(precisions[i], 4)),
            "recall": float(round(recalls[i], 4)),
        }
        for i in sampled
    ]


def _per_cluster_size_breakdown(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: pd.Series,
    threshold: float,
) -> dict[str, dict]:
    predictions = (scores >= threshold).astype(int)
    cluster_size = groups.map(groups.value_counts())
    out: dict[str, dict] = {}
    for label, mask in [
        ("singleton_groups", cluster_size == 1),
        ("small_groups_2", cluster_size == 2),
        ("medium_groups_3_to_5", cluster_size.between(3, 5)),
        ("large_groups_6_plus", cluster_size >= 6),
    ]:
        mask_arr = mask.to_numpy()
        n = int(mask_arr.sum())
        if n == 0:
            out[label] = {"count": 0}
            continue
        y_subset = y_true[mask_arr]
        p_subset = predictions[mask_arr]
        tn, fp, fn, tp = confusion_matrix(
            y_subset, p_subset, labels=[0, 1]
        ).ravel()
        out[label] = {
            "count": n,
            "positive_rate": round(float(y_subset.mean()), 4),
            "precision": round(
                precision_score(y_subset, p_subset, zero_division=0), 4
            ),
            "recall": round(
                recall_score(y_subset, p_subset, zero_division=0), 4
            ),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }
    return out


def _precision_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    k = min(k, len(labels))
    top_indices = np.argsort(scores)[::-1][:k]
    return float(labels[top_indices].mean())


def _print_human_summary(report: dict) -> None:
    print()
    print("=" * 72)
    print(f"Threshold report — {report['model_variant']}")
    print("=" * 72)
    print(
        f"Test rows: {report['rows_test']}  |  "
        f"Frauds: {report['frauds_in_test']}  |  "
        f"Positive rate: {report['positive_rate_test']:.4f}"
    )

    print("\nTop-K precision:")
    for k, v in report["topk_precision"].items():
        print(f"  {k:>20}: {v:.4f}")

    print("\nBest thresholds:")
    for metric, info in report["best_thresholds"].items():
        print(
            f"  {metric:>6}: t={info['threshold']:.3f}  "
            f"P={info['precision']:.4f}  R={info['recall']:.4f}  "
            f"F1={info['f1']:.4f}  F0.5={info['f0_5']:.4f}  F2={info['f2']:.4f}  "
            f"FP={info['fp']}  FN={info['fn']}"
        )

    print("\nPrecision target → required threshold (max recall at that precision):")
    for row in report["precision_target_thresholds"]:
        if row["threshold"] is None:
            print(f"  P>={row['precision_target']}: NOT REACHABLE")
        else:
            print(
                f"  P>={row['precision_target']:.2f}: t={row['threshold']:.3f}  "
                f"P_achieved={row['precision_achieved']:.4f}  "
                f"R={row['recall_at_threshold']:.4f}"
            )

    print("\nPer-cluster-size breakdown (at best-F1 threshold):")
    for label, info in report["cluster_size_breakdown"].items():
        if info["count"] == 0:
            print(f"  {label}: empty")
            continue
        print(
            f"  {label}: n={info['count']}  "
            f"posrate={info['positive_rate']:.4f}  "
            f"P={info['precision']:.4f}  R={info['recall']:.4f}  "
            f"FP={info['fp']}  FN={info['fn']}"
        )


if __name__ == "__main__":
    main()
