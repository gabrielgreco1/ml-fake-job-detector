from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fake_job_detector.config import TrainingConfig
from src.fake_job_detector.data import load_dataset, resolve_dataset_path
from src.fake_job_detector.evaluation import evaluate_model
from src.fake_job_detector.grouping import build_template_groups
from src.fake_job_detector.model import create_model
from src.fake_job_detector.split import grouped_split_indices
from src.fake_job_detector.structured_features import build_structured_feature_frame


OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "reports"
REPORT_PATH = OUTPUT_DIR / "llm_error_report.json"
EXAMPLES_PATH = OUTPUT_DIR / "llm_error_examples.jsonl"

TEXT_COLUMNS = [
    "title",
    "location",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]

STRUCTURED_GLANCE_COLUMNS = [
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
    "department",
    "salary_range",
]


def main() -> None:
    config = TrainingConfig()
    model_variant = "text_embedding_plus_structured_catboost"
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
    y_test = labels.iloc[test_idx]
    test_groups = groups.iloc[test_idx].reset_index(drop=True)

    model = create_model(model_variant, config)
    model.fit(train_df, y_train)

    probabilities = model.predict_proba(test_df)[:, 1]
    predictions = model.predict(test_df)
    metrics = evaluate_model(model, test_df, y_test)

    analysis_df = build_analysis_frame(
        test_df=test_df,
        y_test=y_test.reset_index(drop=True),
        probabilities=probabilities,
        predictions=predictions,
        groups=test_groups,
    )
    report = build_llm_report(
        config=config,
        dataset_path=dataset_path,
        model_variant=model_variant,
        metrics=metrics,
        analysis_df=analysis_df,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_examples_jsonl(analysis_df, EXAMPLES_PATH)

    print(f"LLM report saved to: {REPORT_PATH}")
    print(f"LLM examples saved to: {EXAMPLES_PATH}")


def build_analysis_frame(
    *,
    test_df: pd.DataFrame,
    y_test: pd.Series,
    probabilities: pd.Series,
    predictions: pd.Series,
    groups: pd.Series,
) -> pd.DataFrame:
    raw = test_df.reset_index().rename(columns={"index": "row_index"}).copy()
    raw["true_label"] = y_test.to_numpy()
    raw["predicted_label"] = predictions
    raw["fraud_probability"] = probabilities
    raw["group_id"] = groups.to_numpy()
    raw["error_type"] = raw.apply(classify_error_type, axis=1)

    structured_df, categorical_columns, numeric_columns = build_structured_feature_frame(test_df)
    structured_df = structured_df.reset_index(drop=True)
    for column in categorical_columns + numeric_columns:
        raw[column] = structured_df[column]

    raw["title_norm"] = raw.get("title", "").fillna("").astype(str).str.lower().str.strip()
    raw["description_prefix"] = (
        raw.get("description", "").fillna("").astype(str).str.slice(0, 240).str.strip()
    )
    raw["company_profile_prefix"] = (
        raw.get("company_profile", "").fillna("").astype(str).str.slice(0, 160).str.strip()
    )
    raw["combined_length"] = (
        raw.get("title_len", 0).fillna(0)
        + raw.get("description_len", 0).fillna(0)
        + raw.get("requirements_len", 0).fillna(0)
        + raw.get("benefits_len", 0).fillna(0)
    )
    return raw


def classify_error_type(row: pd.Series) -> str:
    true_label = int(row["true_label"])
    predicted_label = int(row["predicted_label"])
    if true_label == 1 and predicted_label == 1:
        return "true_positive"
    if true_label == 0 and predicted_label == 0:
        return "true_negative"
    if true_label == 0 and predicted_label == 1:
        return "false_positive"
    return "false_negative"


def build_llm_report(
    *,
    config: TrainingConfig,
    dataset_path: Path,
    model_variant: str,
    metrics: dict,
    analysis_df: pd.DataFrame,
) -> dict[str, object]:
    confusion = metrics["confusion_matrix"]
    fp_df = analysis_df.loc[analysis_df["error_type"] == "false_positive"].copy()
    fn_df = analysis_df.loc[analysis_df["error_type"] == "false_negative"].copy()
    tp_df = analysis_df.loc[analysis_df["error_type"] == "true_positive"].copy()
    tn_df = analysis_df.loc[analysis_df["error_type"] == "true_negative"].copy()

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "intent": (
            "This report is designed to be passed to an LLM so it can analyze the "
            "current model's failure modes and propose training corrections."
        ),
        "dataset": {
            "path": str(dataset_path),
            "rows_in_evaluation": int(len(analysis_df)),
            "positive_rate_in_evaluation": round(float(analysis_df["true_label"].mean()), 6),
        },
        "model": {
            "variant": model_variant,
            "split_strategy": "grouped_template",
            "grouping_rule": (
                "Normalized title + first 300 chars of description + first 120 chars "
                "of company_profile."
            ),
        },
        "metrics": {
            "accuracy": round(metrics["accuracy"], 6),
            "precision": round(metrics["precision"], 6),
            "recall": round(metrics["recall"], 6),
            "f1": round(metrics["f1"], 6),
            "roc_auc": round(metrics["roc_auc"], 6),
            "pr_auc": round(metrics["pr_auc"], 6),
            "top_50_precision": round(metrics.get("top_50_precision", 0.0), 6),
            "top_100_precision": round(metrics.get("top_100_precision", 0.0), 6),
            "top_200_precision": round(metrics.get("top_200_precision", 0.0), 6),
            "top_500_precision": round(metrics.get("top_500_precision", 0.0), 6),
            "confusion_matrix": confusion,
            "confusion_human": {
                "true_negatives": int(confusion[0][0]),
                "false_positives": int(confusion[0][1]),
                "false_negatives": int(confusion[1][0]),
                "true_positives": int(confusion[1][1]),
            },
        },
        "analysis_focus": {
            "primary_goal": (
                "Reduce false positives without collapsing recall. The report should "
                "be used to identify systematic patterns that make legitimate jobs "
                "look fraudulent to the model."
            ),
            "secondary_goal": (
                "Find whether failure clusters are driven by template repetition, "
                "missingness patterns, sparse metadata, or semantic ambiguity in text."
            ),
        },
        "feature_schema_for_llm": {
            "text_columns": TEXT_COLUMNS,
            "structured_glance_columns": STRUCTURED_GLANCE_COLUMNS,
            "derived_structured_columns": [
                "has_salary_range",
                "salary_min",
                "salary_max",
                "salary_span",
                "title_len",
                "company_profile_len",
                "description_len",
                "requirements_len",
                "benefits_len",
                "location_missing",
                "department_missing",
                "salary_range_missing",
                "company_profile_missing",
                "description_missing",
                "requirements_missing",
                "benefits_missing",
                "employment_type_missing",
                "required_experience_missing",
                "required_education_missing",
                "industry_missing",
                "function_missing",
            ],
        },
        "aggregate_findings": {
            "false_positive_template_clusters": summarize_group_clusters(fp_df),
            "false_negative_template_clusters": summarize_group_clusters(fn_df),
            "false_positive_title_patterns": summarize_title_patterns(fp_df),
            "false_negative_title_patterns": summarize_title_patterns(fn_df),
            "fp_vs_tn_feature_shift": compare_segment_features(fp_df, tn_df),
            "fn_vs_tp_feature_shift": compare_segment_features(fn_df, tp_df),
            "error_probability_summary": probability_summary(fp_df, fn_df, tp_df, tn_df),
        },
        "examples_for_llm": {
            "false_positives_high_confidence": select_examples(
                fp_df, sort_column="fraud_probability", ascending=False, limit=24
            ),
            "false_negatives_low_confidence": select_examples(
                fn_df, sort_column="fraud_probability", ascending=True, limit=24
            ),
            "false_negatives_near_miss": select_examples(
                fn_df, sort_column="fraud_probability", ascending=False, limit=12
            ),
            "true_positives_reference": select_examples(
                tp_df, sort_column="fraud_probability", ascending=False, limit=12
            ),
        },
        "llm_tasking": {
            "instructions": [
                "Look for systematic error clusters instead of isolated rows.",
                "Separate feature problems from label noise hypotheses.",
                "Propose training changes that can realistically be tested locally.",
                "Prioritize interventions likely to reduce false positives while keeping recall above roughly 0.75.",
                "When suggesting feature removals, justify them with the aggregate error patterns in this report.",
            ],
            "suggested_questions": [
                "Which false-positive clusters share the same metadata sparsity pattern?",
                "Do the false positives look like low-information but legitimate templates?",
                "Are some industries, functions, or locations over-penalized by the model?",
                "Would a multi-stage classifier or reranker likely help more than a single-model retrain?",
                "Are the false negatives semantically different from the frauds the model already catches?",
            ],
            "expected_output_format": {
                "root_causes": "list of concrete hypotheses with evidence from report sections",
                "training_changes": "ordered list of experiments with expected precision/recall effect",
                "data_changes": "ordered list of deduping/grouping/label audit ideas",
                "risk_notes": "what could regress if each change is applied",
            },
        },
    }
    return report


def summarize_group_clusters(segment_df: pd.DataFrame, limit: int = 12) -> list[dict[str, object]]:
    if segment_df.empty:
        return []
    grouped = (
        segment_df.groupby("group_id")
        .agg(
            count=("row_index", "count"),
            avg_probability=("fraud_probability", "mean"),
            max_probability=("fraud_probability", "max"),
            title_examples=("title", lambda values: most_common_strings(values, 3)),
            locations=("location", lambda values: most_common_strings(values, 3)),
            industries=("industry", lambda values: most_common_strings(values, 3)),
        )
        .reset_index()
        .sort_values(["count", "avg_probability"], ascending=[False, False])
        .head(limit)
    )
    results = []
    for row in grouped.to_dict(orient="records"):
        cluster_rows = segment_df.loc[segment_df["group_id"] == row["group_id"]]
        results.append(
            {
                "group_id": row["group_id"],
                "count": int(row["count"]),
                "avg_probability": round(float(row["avg_probability"]), 6),
                "max_probability": round(float(row["max_probability"]), 6),
                "title_examples": row["title_examples"],
                "locations": row["locations"],
                "industries": row["industries"],
                "description_prefix_sample": truncate_text(
                    cluster_rows.iloc[0].get("description_prefix", ""), 240
                ),
                "company_profile_prefix_sample": truncate_text(
                    cluster_rows.iloc[0].get("company_profile_prefix", ""), 160
                ),
            }
        )
    return results


def summarize_title_patterns(segment_df: pd.DataFrame, limit: int = 15) -> list[dict[str, object]]:
    if segment_df.empty:
        return []
    counts = (
        segment_df["title_norm"]
        .value_counts()
        .head(limit)
        .rename_axis("title_norm")
        .reset_index(name="count")
    )
    results = []
    for row in counts.to_dict(orient="records"):
        title_rows = segment_df.loc[segment_df["title_norm"] == row["title_norm"]]
        results.append(
            {
                "title_norm": row["title_norm"],
                "count": int(row["count"]),
                "avg_probability": round(float(title_rows["fraud_probability"].mean()), 6),
                "locations": most_common_strings(title_rows["location"], 3),
                "industries": most_common_strings(title_rows["industry"], 3),
            }
        )
    return results


def compare_segment_features(
    segment_df: pd.DataFrame, reference_df: pd.DataFrame
) -> dict[str, object]:
    if segment_df.empty or reference_df.empty:
        return {}

    binary_columns = [
        column
        for column in [
            "telecommuting",
            "has_company_logo",
            "has_questions",
            "has_salary_range",
            "location_missing",
            "department_missing",
            "salary_range_missing",
            "company_profile_missing",
            "description_missing",
            "requirements_missing",
            "benefits_missing",
            "employment_type_missing",
            "required_experience_missing",
            "required_education_missing",
            "industry_missing",
            "function_missing",
        ]
        if column in segment_df.columns and column in reference_df.columns
    ]
    length_columns = [
        column
        for column in [
            "title_len",
            "company_profile_len",
            "description_len",
            "requirements_len",
            "benefits_len",
            "combined_length",
            "salary_min",
            "salary_max",
            "salary_span",
        ]
        if column in segment_df.columns and column in reference_df.columns
    ]
    categorical_columns = [
        column
        for column in ["location", "department", "employment_type", "required_experience", "industry", "function"]
        if column in segment_df.columns and column in reference_df.columns
    ]

    return {
        "binary_rate_deltas": [
            {
                "feature": column,
                "segment_rate": round(float(segment_df[column].fillna(0).mean()), 6),
                "reference_rate": round(float(reference_df[column].fillna(0).mean()), 6),
                "delta": round(
                    float(segment_df[column].fillna(0).mean() - reference_df[column].fillna(0).mean()),
                    6,
                ),
            }
            for column in binary_columns
        ],
        "numeric_mean_deltas": [
            {
                "feature": column,
                "segment_mean": round(float(pd.to_numeric(segment_df[column], errors="coerce").mean()), 6),
                "reference_mean": round(float(pd.to_numeric(reference_df[column], errors="coerce").mean()), 6),
                "delta": round(
                    float(
                        pd.to_numeric(segment_df[column], errors="coerce").mean()
                        - pd.to_numeric(reference_df[column], errors="coerce").mean()
                    ),
                    6,
                ),
            }
            for column in length_columns
        ],
        "top_categorical_overrepresentation": [
            summarize_categorical_delta(segment_df, reference_df, column)
            for column in categorical_columns
        ],
    }


def summarize_categorical_delta(
    segment_df: pd.DataFrame, reference_df: pd.DataFrame, column: str
) -> dict[str, object]:
    segment_counter = Counter(
        segment_df[column].fillna("__MISSING__").astype(str).tolist()
    )
    reference_counter = Counter(
        reference_df[column].fillna("__MISSING__").astype(str).tolist()
    )
    segment_total = max(sum(segment_counter.values()), 1)
    reference_total = max(sum(reference_counter.values()), 1)

    scored = []
    for value, count in segment_counter.items():
        seg_rate = count / segment_total
        ref_rate = reference_counter.get(value, 0) / reference_total
        scored.append(
            {
                "value": value,
                "segment_rate": round(seg_rate, 6),
                "reference_rate": round(ref_rate, 6),
                "delta": round(seg_rate - ref_rate, 6),
                "segment_count": int(count),
            }
        )
    scored.sort(key=lambda item: (item["delta"], item["segment_count"]), reverse=True)
    return {"feature": column, "top_values": scored[:8]}


def probability_summary(
    fp_df: pd.DataFrame,
    fn_df: pd.DataFrame,
    tp_df: pd.DataFrame,
    tn_df: pd.DataFrame,
) -> dict[str, object]:
    return {
        "false_positive": summarize_probability_segment(fp_df),
        "false_negative": summarize_probability_segment(fn_df),
        "true_positive": summarize_probability_segment(tp_df),
        "true_negative": summarize_probability_segment(tn_df),
    }


def summarize_probability_segment(segment_df: pd.DataFrame) -> dict[str, object]:
    if segment_df.empty:
        return {}
    series = segment_df["fraud_probability"]
    return {
        "count": int(len(segment_df)),
        "mean": round(float(series.mean()), 6),
        "median": round(float(series.median()), 6),
        "p10": round(float(series.quantile(0.10)), 6),
        "p90": round(float(series.quantile(0.90)), 6),
        "min": round(float(series.min()), 6),
        "max": round(float(series.max()), 6),
    }


def select_examples(
    segment_df: pd.DataFrame,
    *,
    sort_column: str,
    ascending: bool,
    limit: int,
) -> list[dict[str, object]]:
    if segment_df.empty:
        return []
    selected = segment_df.sort_values(sort_column, ascending=ascending).head(limit)
    return [serialize_example(row) for _, row in selected.iterrows()]


def serialize_example(row: pd.Series) -> dict[str, object]:
    payload = {
        "row_index": int(row["row_index"]),
        "group_id": row["group_id"],
        "error_type": row["error_type"],
        "true_label": int(row["true_label"]),
        "predicted_label": int(row["predicted_label"]),
        "fraud_probability": round(float(row["fraud_probability"]), 6),
    }
    for column in TEXT_COLUMNS + STRUCTURED_GLANCE_COLUMNS:
        if column in row:
            value = row[column]
            if pd.isna(value):
                payload[column] = None
            elif column in {"company_profile", "description", "requirements", "benefits"}:
                payload[column] = truncate_text(str(value), 1200)
            else:
                payload[column] = value
    for column in [
        "has_salary_range",
        "salary_min",
        "salary_max",
        "salary_span",
        "title_len",
        "company_profile_len",
        "description_len",
        "requirements_len",
        "benefits_len",
        "location_missing",
        "department_missing",
        "salary_range_missing",
        "company_profile_missing",
        "description_missing",
        "requirements_missing",
        "benefits_missing",
        "employment_type_missing",
        "required_experience_missing",
        "required_education_missing",
        "industry_missing",
        "function_missing",
        "combined_length",
    ]:
        if column in row:
            value = row[column]
            payload[column] = None if pd.isna(value) else value
    return payload


def write_examples_jsonl(analysis_df: pd.DataFrame, output_path: Path) -> None:
    records = []
    for error_type in ["false_positive", "false_negative", "true_positive"]:
        segment = analysis_df.loc[analysis_df["error_type"] == error_type]
        if error_type == "false_negative":
            selected = segment.sort_values("fraud_probability", ascending=True).head(48)
        else:
            selected = segment.sort_values("fraud_probability", ascending=False).head(48)
        records.extend(serialize_example(row) for _, row in selected.iterrows())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def most_common_strings(values: pd.Series, limit: int) -> list[str]:
    counter = Counter(
        value.strip()
        for value in values.fillna("").astype(str)
        if value.strip()
    )
    return [value for value, _ in counter.most_common(limit)]


def truncate_text(value: str, limit: int) -> str:
    value = value.strip()
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."


if __name__ == "__main__":
    main()
