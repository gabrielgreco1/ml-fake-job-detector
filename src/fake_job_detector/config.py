from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TrainingConfig:
    data_path: Path = Path("fake_job_postings.csv")
    kaggle_dataset: str = "shivamb/real-or-fake-fake-jobposting-prediction"
    target_column: str = "fraudulent"
    artifacts_dir: Path = Path("artifacts")
    cache_dir: Path = Path("artifacts/cache")
    test_size: float = 0.2
    ensemble_meta_size: float = 0.25
    random_state: int = 42
    benchmark_group_splits: int = 5
    calibration_cv: int = 3
    text_embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    catboost_iterations: int = 180
    catboost_depth: int = 6
    catboost_learning_rate: float = 0.05
    catboost_eval_fraction: float = 0.15
    # Cluster weighting reduz peso de templates repetidos no treino, com a ideia
    # de evitar que poucos grupos massivos dominem o gradiente. Em
    # experimentação local com o dataset Kaggle (ver
    # artifacts/audit/cluster_weighting_experiment.md), o efeito foi
    # ligeiramente negativo: 79.7% do treino já é composto por singletons, e
    # reduzir o peso dos clusters grandes apaga justamente o sinal de
    # "template repetido = fraude" (ex.: Cartwright). Default mantido em False;
    # ligue caso o treino passe a usar um dataset com mais near-duplicates.
    use_cluster_weighting: bool = False
    cluster_weight_floor: float = 0.2
    group_description_chars: int = 300
    group_company_profile_chars: int = 120
    # Strategy used to build template groups for the grouped_template split.
    #   - byte_hash: hash de title + descrição truncada + perfil truncado (rápido,
    #     default; usado historicamente neste projeto).
    #   - semantic: embedding cosseno + union-find sobre near-duplicates. Pega
    #     templates parafraseados que o byte hash perde (ex.: Sydney
    #     Casual/Part-Time em 2 grupos), com custo de treino ~1 min extra.
    grouping_strategy: str = "byte_hash"
    semantic_grouping_threshold: float = 0.92
    text_columns: list[str] = field(
        default_factory=lambda: [
            "title",
            "location",
            "company_profile",
            "description",
            "requirements",
            "benefits",
        ]
    )
    categorical_columns: list[str] = field(
        default_factory=lambda: [
            "department",
            "employment_type",
            "required_experience",
            "required_education",
            "industry",
            "function",
        ]
    )
    numeric_columns: list[str] = field(
        default_factory=lambda: [
            "telecommuting",
            "has_company_logo",
            "has_questions",
            "has_salary_range",
            "salary_min",
            "salary_max",
            "salary_span",
        ]
    )


VALID_MODEL_VARIANTS = (
    "structured_only",
    "structured_logreg_calibrated",
    "structured_catboost",
    "text_only",
    "text_embedding_logreg",
    "text_embedding_plus_structured_catboost",
    "text_embedding_plus_structured_catboost_plus_reranker",
    "ensemble",
)
VALID_SPLIT_STRATEGIES = ("grouped_template", "random")
