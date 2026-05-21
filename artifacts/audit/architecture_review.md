# Architecture review (final pass)

Auditoria do estado do código após todas as mudanças do plano de evolução.
Objetivo: garantir que cada módulo tem propósito único, remover dead code,
fechar gaps de `.gitignore`, e deixar o repo enxuto para próximos
iteradores.

## Mudanças aplicadas

### 1. Dead code removido

| Arquivo | Linhas | Motivo |
|---|---:|---|
| `src/fake_job_detector/catboost_experiment.py` | 206 | Duplicava `StructuredCatBoostFraudModel`; só usado por `catboost_compare.py`. |
| `experiments/catboost_compare.py` | 50 | Único consumidor de `catboost_experiment.py`; redundante com `benchmark_variants.py`. |
| `__pycache__/predict.cpython-314.pyc`, `train.cpython-314.pyc` | — | Bytecode gerado, não deveria estar versionado. |
| `import math` em `grouping.py` | 1 | Adicionado por engano em task #4, nunca usado. |

Total de dead code removido: ~257 linhas.

### 2. Artefatos pesados removidos do repo

| Arquivo | Tamanho | Motivo |
|---|---:|---|
| `artifacts/predictions_smoke.csv` | 48 MB | Dump de predições, regenerável; .gitignore agora cobre. |
| `catboost_info/` | 128 KB | Output do CatBoost; metadata efêmera. |
| `.DS_Store` | 6 KB | Macos junk. |
| `checkpoints/` | vazio | Diretório criado pelo treino do CrossEncoder (HuggingFace default), agora ignorado. |

### 3. `.gitignore` atualizado

Adicionados padrões que estavam faltando:

- `.DS_Store`
- `fake_job_postings.csv` (CSV principal, baixado via kagglehub)
- `artifacts/cache/` (157 MB de embeddings cacheados)
- `artifacts/reranker/` (futuras serializações do cross-encoder)
- `catboost_info/`, `checkpoints/`
- Exceções explícitas para `artifacts/audit/` e `artifacts/reports/` —
  esses contêm os deliverables versionados (audit CSVs, relatórios LLM).

### 4. Estado final do código (após cleanup)

```
src/fake_job_detector/
├── __init__.py             2 linhas  — package docstring
├── artifacts.py           24 linhas  — save/load model + metrics
├── config.py              87 linhas  — TrainingConfig + VALID_MODEL_VARIANTS
├── data.py                50 linhas  — leitura do CSV + fallback kagglehub
├── embeddings.py          75 linhas  — SentenceEmbeddingEncoder + cache
├── evaluation.py          52 linhas  — metrics agregadas
├── features.py            42 linhas  — pipeline textual (TF-IDF branch)
├── grouping.py           158 linhas  — byte_hash + semantic + cluster weights
├── model.py              571 linhas  — todas as variantes + factory
├── predict_cli.py         60 linhas  — CLI de inferência
├── reranker.py           235 linhas  — cross-encoder stage 2
├── split.py               36 linhas  — random + grouped split helpers
├── structured_features.py  300 linhas — features tabulares + scam patterns
└── train_cli.py          225 linhas  — CLI de treino

experiments/
├── benchmark_variants.py   139 linhas — comparativo das variantes
├── build_audit_set.py      427 linhas — extrai candidatos a audit (task #1)
├── error_report_for_llm.py 590 linhas — gera JSON/JSONL para análise LLM
└── threshold_report.py     329 linhas — PR curve + operating points
```

## Avaliações que não viraram mudança

- **`__init__.py` vazio**: deixei como está. Projeto é CLI-driven; expor API
  pública só faria sentido se houvesse consumidor externo do pacote.
- **`model.py` com 571 linhas**: é o maior, mas cada classe tem responsabilidade
  clara (uma família = uma classe). Dividir agora seria *fragmentação*, não
  organização. O candidato a extrair se virar a linha de evolução: o factory
  `create_model` + tabela de variantes. Adiar.
- **`StructuredOnlyFraudModel`, `TextOnlyFraudModel`,
  `StructuredCalibratedFraudModel`**: parecem semi-órfãos (só usados pelo
  `FraudEnsembleModel` e por baselines do `benchmark_variants.py`), mas
  ainda são úteis para comparações. Mantidos.
- **`evaluation.py` (52 linhas)** e **`features.py` (42 linhas)**: poderiam
  fundir, mas o ganho é cosmético. Mantidos separados.

## Observações para a próxima iteração

- **Serialização do two-stage**: o `TextEmbeddingStructuredCatBoostWithRerankerFraudModel`
  contém um `CrossEncoder` (torch state). `joblib.dump` deve funcionar via
  pickle, mas não validei end-to-end. Recomendação: adicionar
  `save()/load()` explícitos quando esse variant virar padrão de produção,
  serializando o cross-encoder via `encoder.save(path)` separadamente.
- **`predict_cli.py` ainda não testa explicitamente o two-stage variant
  carregado de disco**. Quando promovermos como default, vale rodar um
  smoke test end-to-end (`train` → `predict`).
- **`catboost_compare.py` saiu, mas `benchmark_variants.py` ficou**. Se for
  rodado, vai treinar **8 variantes** (com a do reranker). Considere
  excluir o reranker da rotação automática — ele leva ~3 min sozinho.

## Critério de sucesso

> nenhum import órfão, nenhum dead code, repo limpo, módulos com
> responsabilidade única documentada

- Imports: todos resolvem (`python -c "from src... import ..."` smoke
  validou).
- Dead code: 257 linhas removidas; restante auditado e justificado.
- Repo: 48 MB de junk removidos do diretório versionado; .gitignore cobre
  futuro.
- Responsabilidade: cada módulo restante documentada na seção "Estado
  final do código" acima.
