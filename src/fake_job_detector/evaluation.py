from __future__ import annotations

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import pandas as pd


def evaluate_model(model: object, features: pd.DataFrame, labels: pd.Series) -> dict:
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    top_k_precision = {
        f"top_{k}_precision": _top_k_precision(labels, probabilities, k)
        for k in (50, 100, 200, 500)
        if len(labels) >= k
    }

    metrics = {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "roc_auc": roc_auc_score(labels, probabilities),
        "pr_auc": average_precision_score(labels, probabilities),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
        "classification_report": classification_report(
            labels,
            predictions,
            zero_division=0,
            output_dict=True,
        ),
    }
    metrics.update(top_k_precision)
    return metrics


def _top_k_precision(labels: pd.Series, probabilities: pd.Series, k: int) -> float:
    ranking = (
        pd.DataFrame({"label": labels.to_numpy(), "probability": probabilities})
        .sort_values("probability", ascending=False)
        .head(k)
    )
    if ranking.empty:
        return 0.0
    return float(ranking["label"].mean())
