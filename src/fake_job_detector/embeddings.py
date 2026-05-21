from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import TrainingConfig
from .features import combine_text_columns


class SentenceEmbeddingEncoder:
    """Caches sentence embeddings to keep repeated experiments cheap."""

    def __init__(self, config: TrainingConfig | None = None) -> None:
        self.config = config or TrainingConfig()
        self._model = None

    def encode_frame(self, df: pd.DataFrame) -> np.ndarray:
        texts = combine_text_columns(
            df,
            [column for column in self.config.text_columns if column in df.columns],
        )
        return self.encode_texts(texts.tolist())

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        cache_path = self._cache_path(texts)
        if cache_path.exists():
            return joblib.load(cache_path)

        model = self._load_model()
        embeddings = model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(embeddings, cache_path)
        return embeddings

    def _cache_path(self, texts: list[str]) -> Path:
        digest = hashlib.sha1()
        digest.update(self.config.text_embedding_model_name.encode("utf-8"))
        digest.update(str(len(texts)).encode("utf-8"))
        for text in texts:
            digest.update(text.encode("utf-8", errors="ignore"))
            digest.update(b"\0")
        filename = f"embeddings_{digest.hexdigest()[:16]}.joblib"
        return self.config.cache_dir / filename

    def _load_model(self):
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "sentence-transformers is required for embedding-based models. "
                "Install it before running text_embedding variants."
            ) from exc

        try:
            self._model = SentenceTransformer(
                self.config.text_embedding_model_name,
                local_files_only=True,
            )
        except OSError:
            self._model = SentenceTransformer(self.config.text_embedding_model_name)
        return self._model
