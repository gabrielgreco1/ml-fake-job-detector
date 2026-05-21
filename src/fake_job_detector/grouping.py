from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

from .config import TrainingConfig


def build_template_groups(
    df: pd.DataFrame, config: TrainingConfig | None = None
) -> pd.Series:
    """Create template groups to reduce train/test leakage.

    Dispatcher: usa `config.grouping_strategy` para decidir entre o hash
    byte-level (rápido) e o agrupamento semântico (mais robusto a
    near-duplicates parafraseados). Default = `byte_hash`, mantido para
    estabilidade do benchmark histórico.
    """
    config = config or TrainingConfig()
    if config.grouping_strategy == "semantic":
        return build_semantic_template_groups(
            df, config, similarity_threshold=config.semantic_grouping_threshold
        )
    return _build_byte_hash_template_groups(df, config)


def _build_byte_hash_template_groups(
    df: pd.DataFrame, config: TrainingConfig
) -> pd.Series:
    """Hash-based grouping: title normalizado + descrição/profile truncados."""
    title = df.get("title", pd.Series("", index=df.index)).fillna("").astype(str)
    description = (
        df.get("description", pd.Series("", index=df.index)).fillna("").astype(str)
    )
    company_profile = (
        df.get("company_profile", pd.Series("", index=df.index)).fillna("").astype(str)
    )

    normalized_title = title.map(_normalize_text)
    normalized_description = description.str.slice(
        0, config.group_description_chars
    ).map(_normalize_text)
    normalized_company_profile = company_profile.str.slice(
        0, config.group_company_profile_chars
    ).map(_normalize_text)

    signature = (
        normalized_title
        + "||"
        + normalized_description
        + "||"
        + normalized_company_profile
    )
    return signature.map(_stable_hash)


def build_semantic_template_groups(
    df: pd.DataFrame,
    config: TrainingConfig | None = None,
    *,
    similarity_threshold: float = 0.92,
    chunk_size: int = 1024,
) -> pd.Series:
    """Agrupa anúncios por similaridade semântica de título + descrição.

    Calcula embeddings de `title + first 500 chars description` e une via
    union-find os pares com cosseno >= `similarity_threshold`. Seeded por
    `build_template_groups` (byte hash) — pares idênticos byte-a-byte já caem
    no mesmo grupo, e o passo semântico só ADICIONA arestas, nunca remove.

    Mantém threshold alto (0.92) por default para evitar colapsar grupos
    legítimos. Use 0.85 para experimentação mais agressiva.
    """
    from .embeddings import SentenceEmbeddingEncoder

    config = config or TrainingConfig()
    base_groups = _build_byte_hash_template_groups(df, config)
    group_ids = base_groups.tolist()

    title = df.get("title", pd.Series("", index=df.index)).fillna("").astype(str)
    description = (
        df.get("description", pd.Series("", index=df.index)).fillna("").astype(str)
    )
    signature_text = (
        title.str.slice(0, 80) + " | " + description.str.slice(0, 500)
    ).tolist()

    encoder = SentenceEmbeddingEncoder(config)
    embeddings = encoder.encode_texts(signature_text)
    embeddings = _l2_normalize(embeddings)

    parent = {gid: gid for gid in set(group_ids)}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    n = len(embeddings)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        block = embeddings[start:end]
        sims = block @ embeddings.T
        for local_i in range(end - start):
            row = sims[local_i]
            row[start + local_i] = 0.0  # exclude self
            matches = np.where(row >= similarity_threshold)[0]
            global_i = start + local_i
            for j in matches:
                if j == global_i:
                    continue
                union(group_ids[global_i], group_ids[int(j)])

    resolved = [find(gid) for gid in group_ids]
    return pd.Series(resolved, index=df.index)


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return matrix / norms


def compute_cluster_sample_weights(
    groups: pd.Series, floor: float = 0.2
) -> np.ndarray:
    """Compute per-row weights inversely proportional to log(cluster_size).

    Templates massivamente repetidos (ex.: Cartwright Property Mgmt) dominariam o
    gradiente do CatBoost se cada cópia tivesse peso 1. Ponderar por
    `1 / log(1 + size)` força o modelo a aprender padrões generalizáveis em vez
    de memorizar o template. Um `floor` evita que clusters muito grandes virem
    ruído com peso quase zero.
    """
    sizes = groups.map(groups.value_counts()).astype(float)
    raw_weights = 1.0 / (np.log1p(sizes))
    weights = np.maximum(raw_weights.to_numpy(), floor)
    return weights


def _normalize_text(value: str) -> str:
    value = value.lower()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^a-z0-9 ]+", "", value)
    return value.strip()


def _stable_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()
