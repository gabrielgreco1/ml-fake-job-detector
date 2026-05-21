from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import TrainingConfig
from .embeddings import SentenceEmbeddingEncoder
from .features import build_feature_frame
from .grouping import build_template_groups, compute_cluster_sample_weights
from .split import grouped_split_indices, random_split_indices
from .structured_features import (
    STRUCTURED_CATEGORICAL_COLUMNS,
    STRUCTURED_NUMERIC_COLUMNS,
    build_structured_feature_frame,
)


class TextOnlyFraudModel:
    def __init__(self, config: TrainingConfig | None = None) -> None:
        self.config = config or TrainingConfig()
        self.pipeline: Pipeline | None = None
        self.metadata: dict[str, list[str]] = {}

    def fit(self, df: pd.DataFrame, labels: pd.Series) -> "TextOnlyFraudModel":
        features, categorical_columns, numeric_columns = build_feature_frame(df, self.config)
        self.pipeline = _build_text_pipeline(categorical_columns, numeric_columns)
        self.pipeline.fit(features, labels)
        self.metadata = {
            "categorical_columns": categorical_columns,
            "numeric_columns": numeric_columns,
        }
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self._ensure_fitted()
        features, _, _ = build_feature_frame(df, self.config)
        return self.pipeline.predict_proba(features)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df)[:, 1] >= 0.5).astype(int)

    def _ensure_fitted(self) -> None:
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted yet.")


class StructuredOnlyFraudModel:
    def __init__(self, config: TrainingConfig | None = None) -> None:
        self.config = config or TrainingConfig()
        self.pipeline: Pipeline | None = None
        self.metadata: dict[str, list[str]] = {}

    def fit(self, df: pd.DataFrame, labels: pd.Series) -> "StructuredOnlyFraudModel":
        features, categorical_columns, numeric_columns = build_structured_feature_frame(df)
        self.pipeline = _build_structured_pipeline(categorical_columns, numeric_columns)
        self.pipeline.fit(features, labels)
        self.metadata = {
            "categorical_columns": categorical_columns,
            "numeric_columns": numeric_columns,
        }
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self._ensure_fitted()
        features, _, _ = build_structured_feature_frame(df)
        return self.pipeline.predict_proba(features)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df)[:, 1] >= 0.5).astype(int)

    def _ensure_fitted(self) -> None:
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted yet.")


class StructuredCalibratedFraudModel:
    def __init__(self, config: TrainingConfig | None = None) -> None:
        self.config = config or TrainingConfig()
        self.calibrated_model: CalibratedClassifierCV | None = None
        self.metadata: dict[str, list[str]] = {}

    def fit(self, df: pd.DataFrame, labels: pd.Series) -> "StructuredCalibratedFraudModel":
        features, categorical_columns, numeric_columns = build_structured_feature_frame(df)
        base_model = _build_structured_pipeline(categorical_columns, numeric_columns)
        self.calibrated_model = CalibratedClassifierCV(
            estimator=base_model,
            method="sigmoid",
            cv=self.config.calibration_cv,
        )
        self.calibrated_model.fit(features, labels)
        self.metadata = {
            "categorical_columns": categorical_columns,
            "numeric_columns": numeric_columns,
        }
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self._ensure_fitted()
        features, _, _ = build_structured_feature_frame(df)
        return self.calibrated_model.predict_proba(features)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df)[:, 1] >= 0.5).astype(int)

    def _ensure_fitted(self) -> None:
        if self.calibrated_model is None:
            raise RuntimeError("Model is not fitted yet.")


class StructuredCatBoostFraudModel:
    def __init__(self, config: TrainingConfig | None = None) -> None:
        self.config = config or TrainingConfig()
        self.model = None
        self.metadata: dict[str, list[str]] = {}

    def fit(self, df: pd.DataFrame, labels: pd.Series) -> "StructuredCatBoostFraudModel":
        features, categorical_columns, numeric_columns = build_structured_feature_frame(df)
        prepared = _prepare_catboost_structured_frame(
            features, categorical_columns, numeric_columns
        )
        weights = _build_sample_weights(df, self.config)
        x_fit, x_eval, y_fit, y_eval, w_fit, w_eval = train_test_split(
            prepared,
            labels,
            weights,
            test_size=self.config.catboost_eval_fraction,
            random_state=self.config.random_state,
            stratify=labels,
        )
        self.model = _build_catboost_classifier(self.config)
        self.model.fit(
            x_fit,
            y_fit,
            sample_weight=w_fit,
            eval_set=(x_eval, y_eval),
            cat_features=categorical_columns,
            use_best_model=True,
            verbose=False,
        )
        self.metadata = {
            "categorical_columns": categorical_columns,
            "numeric_columns": numeric_columns,
            "cluster_weighting": bool(self.config.use_cluster_weighting),
        }
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self._ensure_fitted()
        features, categorical_columns, numeric_columns = build_structured_feature_frame(df)
        prepared = _prepare_catboost_structured_frame(
            features, categorical_columns, numeric_columns
        )
        return self.model.predict_proba(prepared)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df)[:, 1] >= 0.5).astype(int)

    def _ensure_fitted(self) -> None:
        if self.model is None:
            raise RuntimeError("Model is not fitted yet.")


class TextEmbeddingLogisticFraudModel:
    def __init__(self, config: TrainingConfig | None = None) -> None:
        self.config = config or TrainingConfig()
        self.encoder = SentenceEmbeddingEncoder(self.config)
        self.model: LogisticRegression | None = None
        self.metadata: dict[str, list[str] | str] = {}

    def fit(self, df: pd.DataFrame, labels: pd.Series) -> "TextEmbeddingLogisticFraudModel":
        embeddings = self.encoder.encode_frame(df)
        self.model = LogisticRegression(
            max_iter=2000,
            solver="liblinear",
            class_weight="balanced",
        )
        self.model.fit(embeddings, labels)
        self.metadata = {
            "embedding_model": self.config.text_embedding_model_name,
            "text_columns": [column for column in self.config.text_columns if column in df.columns],
        }
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self._ensure_fitted()
        embeddings = self.encoder.encode_frame(df)
        return self.model.predict_proba(embeddings)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df)[:, 1] >= 0.5).astype(int)

    def _ensure_fitted(self) -> None:
        if self.model is None:
            raise RuntimeError("Model is not fitted yet.")


class TextEmbeddingStructuredCatBoostFraudModel:
    def __init__(self, config: TrainingConfig | None = None) -> None:
        self.config = config or TrainingConfig()
        self.encoder = SentenceEmbeddingEncoder(self.config)
        self.model = None
        self.metadata: dict[str, list[str] | str] = {}
        self.embedding_columns: list[str] = []

    def fit(
        self, df: pd.DataFrame, labels: pd.Series
    ) -> "TextEmbeddingStructuredCatBoostFraudModel":
        structured_features, categorical_columns, numeric_columns = build_structured_feature_frame(df)
        prepared_structured = _prepare_catboost_structured_frame(
            structured_features,
            categorical_columns,
            numeric_columns,
        )
        embeddings = self.encoder.encode_frame(df)
        embedding_df = _embedding_frame(embeddings)
        self.embedding_columns = embedding_df.columns.tolist()
        feature_table = pd.concat(
            [prepared_structured.reset_index(drop=True), embedding_df.reset_index(drop=True)],
            axis=1,
        )
        weights = _build_sample_weights(df, self.config)
        x_fit, x_eval, y_fit, y_eval, w_fit, w_eval = train_test_split(
            feature_table,
            labels,
            weights,
            test_size=self.config.catboost_eval_fraction,
            random_state=self.config.random_state,
            stratify=labels,
        )
        self.model = _build_catboost_classifier(self.config)
        self.model.fit(
            x_fit,
            y_fit,
            sample_weight=w_fit,
            eval_set=(x_eval, y_eval),
            cat_features=categorical_columns,
            use_best_model=True,
            verbose=False,
        )
        self.metadata = {
            "categorical_columns": categorical_columns,
            "numeric_columns": numeric_columns + self.embedding_columns,
            "embedding_model": self.config.text_embedding_model_name,
            "cluster_weighting": bool(self.config.use_cluster_weighting),
        }
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self._ensure_fitted()
        structured_features, categorical_columns, numeric_columns = build_structured_feature_frame(df)
        prepared_structured = _prepare_catboost_structured_frame(
            structured_features,
            categorical_columns,
            numeric_columns,
        )
        embeddings = self.encoder.encode_frame(df)
        embedding_df = _embedding_frame(embeddings, columns=self.embedding_columns)
        feature_table = pd.concat(
            [prepared_structured.reset_index(drop=True), embedding_df.reset_index(drop=True)],
            axis=1,
        )
        return self.model.predict_proba(feature_table)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df)[:, 1] >= 0.5).astype(int)

    def _ensure_fitted(self) -> None:
        if self.model is None:
            raise RuntimeError("Model is not fitted yet.")


class TextEmbeddingStructuredCatBoostWithRerankerFraudModel:
    """Stage 1 (CatBoost híbrido) + stage 2 (CrossEncoder na faixa cinza).

    Stage 1 é o modelo de produção atual. Quando a probabilidade cai na faixa
    cinza configurada (default 0.35–0.80), passamos o texto para um
    cross-encoder fine-tunado naquela região para resolver a ambiguidade.
    """

    def __init__(self, config: TrainingConfig | None = None) -> None:
        from .reranker import FraudCrossEncoderReranker

        self.config = config or TrainingConfig()
        self.stage1 = TextEmbeddingStructuredCatBoostFraudModel(self.config)
        self.reranker = FraudCrossEncoderReranker(self.config)
        self.metadata: dict[str, list[str] | str] = {}

    def fit(
        self, df: pd.DataFrame, labels: pd.Series
    ) -> "TextEmbeddingStructuredCatBoostWithRerankerFraudModel":
        self.stage1.fit(df, labels)
        stage1_train_probs = self.stage1.predict_proba(df)[:, 1]
        self.reranker.fit(df, labels, stage1_train_probs)
        self.metadata = {
            **self.stage1.metadata,
            "reranker_gray_zone": list(self.reranker.gray_zone),
            "reranker_base_model": self.reranker.base_model,
        }
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        stage1_probs = self.stage1.predict_proba(df)[:, 1]
        final_probs = self.reranker.predict_proba(df, stage1_probs)
        return np.stack([1.0 - final_probs, final_probs], axis=1)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df)[:, 1] >= 0.5).astype(int)


class FraudEnsembleModel:
    """Two-branch ensemble with grouped-aware meta split support."""

    def __init__(self, config: TrainingConfig | None = None) -> None:
        self.config = config or TrainingConfig()
        self.text_model: TextOnlyFraudModel | None = None
        self.structured_model: StructuredOnlyFraudModel | None = None
        self.meta_model: LogisticRegression | None = None
        self.text_metadata: dict[str, list[str]] = {}
        self.structured_metadata: dict[str, list[str]] = {}

    def fit(
        self,
        df: pd.DataFrame,
        labels: pd.Series,
        *,
        groups: pd.Series | None = None,
    ) -> "FraudEnsembleModel":
        if groups is None:
            base_idx, meta_idx = random_split_indices(
                df,
                labels,
                test_size=self.config.ensemble_meta_size,
                random_state=self.config.random_state,
            )
        else:
            base_idx, meta_idx = grouped_split_indices(
                df,
                labels,
                groups,
                n_splits=max(int(round(1 / self.config.ensemble_meta_size)), 4),
                random_state=self.config.random_state,
            )

        base_df = df.iloc[base_idx].copy()
        meta_df = df.iloc[meta_idx].copy()
        y_base = labels.iloc[base_idx]
        y_meta = labels.iloc[meta_idx]

        self.text_model = TextOnlyFraudModel(self.config).fit(base_df, y_base)
        self.structured_model = StructuredOnlyFraudModel(self.config).fit(base_df, y_base)
        self.meta_model = LogisticRegression(
            max_iter=1000,
            solver="liblinear",
            class_weight="balanced",
        )

        meta_features = pd.DataFrame(
            {
                "text_probability": self.text_model.predict_proba(meta_df)[:, 1],
                "structured_probability": self.structured_model.predict_proba(meta_df)[:, 1],
            }
        )
        self.meta_model.fit(meta_features, y_meta)

        self.text_metadata = self.text_model.metadata
        self.structured_metadata = self.structured_model.metadata
        return self

    def fit_grouped(self, df: pd.DataFrame, labels: pd.Series) -> "FraudEnsembleModel":
        groups = build_template_groups(df, self.config)
        return self.fit(df, labels, groups=groups)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self._ensure_fitted()
        meta_features = self.component_probabilities(df)
        return self.meta_model.predict_proba(meta_features)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df)[:, 1] >= 0.5).astype(int)

    def component_probabilities(self, df: pd.DataFrame) -> pd.DataFrame:
        self._ensure_fitted()
        return pd.DataFrame(
            {
                "text_probability": self.text_model.predict_proba(df)[:, 1],
                "structured_probability": self.structured_model.predict_proba(df)[:, 1],
            }
        )

    def _ensure_fitted(self) -> None:
        if self.text_model is None or self.structured_model is None or self.meta_model is None:
            raise RuntimeError("Model is not fitted yet.")


def create_model(model_variant: str, config: TrainingConfig) -> object:
    model_builders = {
        "structured_only": StructuredOnlyFraudModel,
        "structured_logreg_calibrated": StructuredCalibratedFraudModel,
        "structured_catboost": StructuredCatBoostFraudModel,
        "text_only": TextOnlyFraudModel,
        "text_embedding_logreg": TextEmbeddingLogisticFraudModel,
        "text_embedding_plus_structured_catboost": TextEmbeddingStructuredCatBoostFraudModel,
        "text_embedding_plus_structured_catboost_plus_reranker": (
            TextEmbeddingStructuredCatBoostWithRerankerFraudModel
        ),
        "ensemble": FraudEnsembleModel,
    }
    if model_variant not in model_builders:
        raise ValueError(f"Unsupported model variant: {model_variant}")
    return model_builders[model_variant](config)


def _build_text_pipeline(
    categorical_columns: list[str], numeric_columns: list[str]
) -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            (
                "word_text",
                TfidfVectorizer(
                    max_features=30000,
                    ngram_range=(1, 2),
                    min_df=2,
                    stop_words="english",
                    sublinear_tf=True,
                ),
                "combined_text",
            ),
            (
                "char_text",
                TfidfVectorizer(
                    max_features=15000,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    sublinear_tf=True,
                ),
                "combined_text",
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                numeric_columns,
            ),
        ],
        remainder="drop",
    )

    model = LogisticRegression(
        max_iter=1200,
        solver="liblinear",
        class_weight="balanced",
    )

    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


def _build_structured_pipeline(
    categorical_columns: list[str], numeric_columns: list[str]
) -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                numeric_columns,
            ),
        ],
        remainder="drop",
    )

    model = LogisticRegression(
        max_iter=2000,
        solver="liblinear",
        class_weight="balanced",
    )

    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


def _build_catboost_classifier(config: TrainingConfig):
    try:
        from catboost import CatBoostClassifier
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "catboost is required for CatBoost-based variants. Install project requirements first."
        ) from exc

    return CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="PRAUC",
        iterations=config.catboost_iterations,
        depth=config.catboost_depth,
        learning_rate=config.catboost_learning_rate,
        l2_leaf_reg=6.0,
        auto_class_weights="Balanced",
        random_seed=config.random_state,
        od_type="Iter",
        od_wait=25,
        verbose=False,
    )


def _prepare_catboost_structured_frame(
    features: pd.DataFrame,
    categorical_columns: list[str],
    numeric_columns: list[str],
) -> pd.DataFrame:
    prepared = features.copy()
    for column in categorical_columns:
        prepared[column] = prepared[column].fillna("__MISSING__").astype(str)
    for column in numeric_columns:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    return prepared[categorical_columns + numeric_columns]


def _embedding_frame(
    embeddings: np.ndarray, columns: list[str] | None = None
) -> pd.DataFrame:
    if columns is None:
        columns = [f"embedding_{index:03d}" for index in range(embeddings.shape[1])]
    return pd.DataFrame(embeddings, columns=columns)


def _build_sample_weights(df: pd.DataFrame, config: TrainingConfig) -> np.ndarray:
    """Return per-row sample weights for CatBoost training.

    Quando `config.use_cluster_weighting` está ativo, dá menos peso a anúncios em
    templates repetidos para forçar generalização. Caso contrário, devolve
    pesos uniformes.
    """
    if not config.use_cluster_weighting:
        return np.ones(len(df), dtype=float)
    groups = build_template_groups(df, config)
    return compute_cluster_sample_weights(groups, floor=config.cluster_weight_floor)
