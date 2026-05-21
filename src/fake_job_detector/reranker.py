"""Cross-encoder reranker used as stage 2 da arquitetura two-stage.

Stage 1 (text_embedding_plus_structured_catboost) é excelente como ranker
global mas concentra os erros na faixa de probabilidade 0.35–0.80 — onde o
sinal estrutural conflita com o sinal textual. O reranker entra apenas nessa
faixa, decide com base no texto cru, e devolve uma probabilidade que substitui
a de stage 1.

Treinamento é confinado aos exemplos do *training set* cuja probabilidade
stage-1 cai na faixa cinza. Isso evita que o reranker reaprenda o que stage 1
já sabe bem.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import TrainingConfig

_DEFAULT_BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_DEFAULT_INSTRUCTION = "Determine if this job posting is fraudulent."
_TEXT_COLUMNS_FOR_RERANKER = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]
_TEXT_TRUNCATE_CHARS = 1600


class FraudCrossEncoderReranker:
    """Treina um CrossEncoder binário sobre a faixa cinza do stage 1.

    Args:
        config: configuração de treino (usa `random_state` para reprodutibilidade).
        gray_zone: faixa (low, high) inclusiva de probabilidade stage-1 onde o
            reranker é treinado e aplicado.
        base_model: identificador HF do cross-encoder pré-treinado.
        num_epochs: épocas de fine-tuning.
        batch_size: batch de treino. Mantenha pequeno em Mac (≤16) para evitar
            estouro de memória.
        learning_rate: lr do AdamW.
    """

    def __init__(
        self,
        config: TrainingConfig | None = None,
        *,
        gray_zone: tuple[float, float] = (0.35, 0.80),
        base_model: str = _DEFAULT_BASE_MODEL,
        num_epochs: int = 3,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        max_length: int = 384,
        instruction: str = _DEFAULT_INSTRUCTION,
    ) -> None:
        self.config = config or TrainingConfig()
        self.gray_zone = gray_zone
        self.base_model = base_model
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_length = max_length
        self.instruction = instruction
        self._encoder = None
        self._save_dir: Path | None = None

    @property
    def is_fitted(self) -> bool:
        return self._encoder is not None

    def fit(
        self,
        df: pd.DataFrame,
        labels: pd.Series,
        stage1_probabilities: np.ndarray,
    ) -> "FraudCrossEncoderReranker":
        labels_arr = labels.reset_index(drop=True).to_numpy()
        in_zone = self._gray_zone_mask(stage1_probabilities)
        if int(in_zone.sum()) == 0:
            raise ValueError(
                "No training examples fall in the configured gray zone."
            )
        train_df = df.iloc[in_zone].reset_index(drop=True)
        train_labels = labels_arr[in_zone]

        texts = _build_text_inputs(train_df)
        pairs = [[self.instruction, text] for text in texts]

        encoder = self._load_encoder()
        examples = _to_input_examples(pairs, train_labels)
        examples = _balance_via_oversampling(
            examples, train_labels, seed=self.config.random_state
        )

        from torch.utils.data import DataLoader

        loader = DataLoader(examples, shuffle=True, batch_size=self.batch_size)
        # CrossEncoder com num_labels=1 usa BinaryCrossEntropy por default.
        encoder.fit(
            train_dataloader=loader,
            epochs=self.num_epochs,
            warmup_steps=max(1, int(0.1 * len(loader) * self.num_epochs)),
            optimizer_params={"lr": self.learning_rate},
            show_progress_bar=False,
        )
        self._encoder = encoder
        return self

    def predict_proba(
        self, df: pd.DataFrame, stage1_probabilities: np.ndarray
    ) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Reranker is not fitted yet.")
        in_zone = self._gray_zone_mask(stage1_probabilities)
        output = stage1_probabilities.copy()
        if int(in_zone.sum()) == 0:
            return output
        subset = df.iloc[in_zone].reset_index(drop=True)
        texts = _build_text_inputs(subset)
        pairs = [[self.instruction, text] for text in texts]
        raw_scores = self._encoder.predict(
            pairs,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        scores = _to_probability(raw_scores)
        output[in_zone] = scores
        return output

    def save(self, path: Path | str) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted reranker.")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._encoder.save(str(path))
        self._save_dir = path
        return path

    def load(self, path: Path | str) -> "FraudCrossEncoderReranker":
        from sentence_transformers import CrossEncoder

        path = Path(path)
        self._encoder = CrossEncoder(str(path), num_labels=1)
        self._save_dir = path
        return self

    def _gray_zone_mask(self, probabilities: np.ndarray) -> np.ndarray:
        lo, hi = self.gray_zone
        return (probabilities >= lo) & (probabilities <= hi)

    def _load_encoder(self):
        if self._encoder is not None:
            return self._encoder
        from sentence_transformers import CrossEncoder

        self._encoder = CrossEncoder(
            self.base_model,
            num_labels=1,
            max_length=self.max_length,
        )
        return self._encoder



def _build_text_inputs(df: pd.DataFrame) -> list[str]:
    parts_by_row: list[list[str]] = []
    for _, row in df.iterrows():
        parts: list[str] = []
        for column in _TEXT_COLUMNS_FOR_RERANKER:
            value = row.get(column) if column in df.columns else None
            if value is None or (isinstance(value, float) and pd.isna(value)):
                continue
            value_str = str(value).strip()
            if not value_str:
                continue
            parts.append(f"[{column.upper()}] {value_str}")
        parts_by_row.append(parts)

    truncated: list[str] = []
    for parts in parts_by_row:
        joined = "\n\n".join(parts)
        if len(joined) > _TEXT_TRUNCATE_CHARS:
            joined = joined[:_TEXT_TRUNCATE_CHARS]
        truncated.append(joined or "[EMPTY]")
    return truncated


def _to_input_examples(pairs: list[list[str]], labels: np.ndarray) -> list:
    from sentence_transformers import InputExample

    return [
        InputExample(texts=pair, label=float(label))
        for pair, label in zip(pairs, labels)
    ]


def _balance_via_oversampling(
    examples: list,
    labels: np.ndarray,
    *,
    seed: int,
) -> list:
    """Oversample positivos até aproximar 50/50.

    Substitui o uso de pos_weight no loss (que mudou de API entre versões do
    sentence-transformers) e funciona sob CrossEncoder.fit padrão.
    """
    rng = np.random.default_rng(seed)
    pos_indices = np.where(labels == 1)[0]
    neg_indices = np.where(labels == 0)[0]
    if len(pos_indices) == 0 or len(neg_indices) == 0:
        return list(examples)
    if len(pos_indices) >= len(neg_indices):
        return list(examples)
    extra_needed = len(neg_indices) - len(pos_indices)
    extra_indices = rng.choice(pos_indices, size=extra_needed, replace=True)
    balanced = list(examples) + [examples[i] for i in extra_indices]
    return balanced


def _to_probability(raw_scores: np.ndarray) -> np.ndarray:
    """Convert raw cross-encoder scores to probabilities in [0, 1].

    `CrossEncoder.predict` with `num_labels=1` returns logits (no sigmoid).
    Apply sigmoid here defensively; if the model was trained with
    `BinaryCrossEntropyLoss` (which already applies sigmoid internally), the
    raw output is already a logit.
    """
    return 1.0 / (1.0 + np.exp(-raw_scores))
