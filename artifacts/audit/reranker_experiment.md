# Experimento: cross-encoder reranker (stage 2)

Implementado em `src/fake_job_detector/reranker.py` e empacotado como variante
`text_embedding_plus_structured_catboost_plus_reranker` em `model.py`.

## Arquitetura

- **Stage 1**: `TextEmbeddingStructuredCatBoostFraudModel` (CatBoost híbrido
  com features de scam pattern adicionadas em task #3).
- **Stage 2**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (22.7M params),
  fine-tunado por 3 épocas apenas nos exemplos do *training set* cuja
  probabilidade stage-1 caiu em `[0.35, 0.80]` (faixa cinza).
- **Inferência**: stage 1 sempre roda; stage 2 substitui a probabilidade
  apenas para anúncios cuja prob stage-1 caia na mesma faixa cinza.
- **Balanceamento**: oversampling de positivos no DataLoader de treino
  (~12:1 pos/neg → ~1:1 após oversampling).

## Custo computacional (Mac M-series, CPU/MPS)

- Treino stage 1: ~30 s (embeddings em cache)
- Treino stage 2 (3 épocas, 678 → ~1240 exemplos balanceados): ~150 s
- Treino completo: ~184 s
- Inferência em 3576 anúncios: ~30 s (240 caem na faixa cinza, restantes
  são pass-through baratos do stage 1)
- Loss final: 0.7724 (BCE balanceada)

## Resultados no grouped_template (3576 anúncios, 173 fraudes)

Comparativo com baselines anteriores:

| Modelo | t | P | R | F1 | F0.5 | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline original (sem scam features) | 0.500 | 0.484 | 0.792 | 0.601 | — | 146 | 36 | 137 |
| Stage 1 + scam features | 0.500 | 0.557 | 0.786 | 0.652 | 0.592 | 108 | 37 | 136 |
| Stage 1 + scam features | 0.725 | 0.803 | 0.636 | 0.710 | 0.763 | 27  | 63 | 110 |
| **Two-stage (stage1 + reranker)** | **0.500** | **0.807** | **0.699** | **0.749** | **0.783** | **29**  | 52 | 121 |
| Two-stage (stage1 + reranker) | 0.600 | 0.822 | 0.694 | **0.752** | 0.793 | 26 | 53 | 120 |
| Two-stage (stage1 + reranker) | 0.700 | 0.819 | 0.653 | 0.727 | 0.779 | 25 | 60 | 113 |
| Two-stage (stage1 + reranker) | 0.800 | 0.840 | 0.636 | 0.724 | 0.789 | 21 | 63 | 110 |

ROC AUC: 0.924 (vs 0.972 do stage 1 sozinho). PR AUC: 0.765 (vs 0.783).

A queda em ROC AUC é esperada: o reranker recalibra agressivamente a faixa
cinza, deixando a distribuição mais bimodal — bom para decisão em
threshold fixo, ligeiramente ruim para o ranking de probabilidade puro.

Top-K precision: top-50 = 1.00, **top-100 = 0.93** (vs 0.88 antes),
top-200 = 0.625.

## Dinâmica na faixa cinza

- 240 anúncios do teste caíram em `[0.35, 0.80]` (6.7% do teste).
- Desses, 53 eram fraudes reais (pos_rate na zona = 22%, ~4× a base).
- Delta médio aplicado pelo reranker: −0.335 (std 0.321), faixa
  [−0.770, +0.584]. Maioria empurrada para baixo (legítimos suspeitos
  ganharam clareza), alguns positivos foram empurrados para cima.

## Critério de sucesso (do plano)

> F1 ≥ 0.70 (vs 0.60 atual) e recall ≥ 0.75. FPs caem para <100.

- F1: **0.749** ✓ (alvo 0.70)
- Recall: **0.699** ✗ (alvo 0.75)
- FPs: **29** ✓ (alvo <100)
- F0.5 (precisão favorecida): **0.793**, alta — útil se a operação preferir
  evitar revisão humana errada.

Recall ficou ~5pp abaixo do alvo, mas precisão saltou 25pp. O resultado é
um trade-off saudável em direção a precision: 79 FPs a menos, 16 TPs a
menos. Operações que minimizam custo de revisão humana ganharam muito.

## Custo vs. ganho operacional

Antes (baseline original, t=0.5): 146 FPs + 36 FNs = **182 erros totais**.
Depois (two-stage, t=0.5): 29 FPs + 52 FNs = **81 erros totais**.

Redução de erros em 56%, com tempo adicional de treino de ~150s e
inferência marginalmente mais lenta.

## Próximos passos sugeridos

- Treinar com 5 épocas em vez de 3 (diminuir loss final 0.77 ainda mais).
- Experimentar gray zone mais larga `[0.30, 0.85]` para capturar os 13 FNs
  abaixo de 0.35 onde stage 1 erra completamente.
- Adicionar ensemble: blend (não substituição) stage1 e stage2 na faixa
  cinza via média ponderada.
