from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .artifacts import load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run predictions with the trained fake job posting classifier."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts/model.joblib"),
        help="Path to the saved model.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="CSV file containing job postings to score.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/predictions.csv"),
        help="Where to write the scored CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found at {args.input}")

    model = load_model(args.model)
    df = pd.read_csv(args.input)
    fraud_probability = model.predict_proba(df)[:, 1]
    prediction = model.predict(df)

    output_df = df.copy()
    output_df["fraud_probability"] = fraud_probability
    if hasattr(model, "component_probabilities"):
        component_df = model.component_probabilities(df)
        for column in component_df.columns:
            output_df[column] = component_df[column]
    output_df["predicted_fraudulent"] = prediction
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(args.output, index=False)

    print(f"Predictions saved to: {args.output}")


if __name__ == "__main__":
    main()
