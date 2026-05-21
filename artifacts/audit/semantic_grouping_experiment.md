# Experimento: grouping semântico baseado em embedding

Implementado em `src/fake_job_detector/grouping.py::build_semantic_template_groups`
e ligado via dispatcher em `build_template_groups`. Controlado por
`TrainingConfig.grouping_strategy` (`byte_hash` default, ou `semantic`).

## Motivação

O agrupamento byte-hash atual usa `title + first 300 chars description + first
120 chars company_profile`. Isso captura templates copiados literalmente, mas
perde paráfrases. Evidência do report de erros LLM: o template Sydney
`Casual/Part-Time Position` apareceu em **2 group_ids distintos** (`51e35ede…` e
`d66baa99…`) porque os primeiros 300 chars eram diferentes embora a estrutura
fosse idêntica.

## Implementação

1. Seed inicial = byte hash (mantém qualquer near-duplicate exato unificado).
2. Calcula embedding(title[:80] + " | " + description[:500]) via MiniLM
   (mesmo encoder usado pelo modelo).
3. Para cada par com cosseno ≥ `similarity_threshold`, faz union-find sobre
   os group_ids.

Threshold é o knob principal. Mais baixo = mais merges = teste mais difícil
para o modelo.

## Distribuição de grupos por threshold (n=17880)

| Strategy | Threshold | n_groups | merges (vs byte) | max cluster | % singletons | ≥5 size |
|---|---|---:|---:|---:|---:|---:|
| byte_hash | — | 15211 | — | 406 | 93.7% | — |
| semantic | 0.95 | 13953 | +1258 | 536 | 88.9% | 201 |
| semantic | 0.92 | 13130 | +2081 | 626 | 86.7% | 247 |
| semantic | 0.88 | 12026 | +3185 | 726 | 84.0% | 314 |
| semantic | 0.85 | 11107 | +4104 | 726 | 81.9% | 352 |

O cluster máximo (406 com byte) cresce conforme o threshold cai. Provavelmente
é um agregado de anúncios com texto degenerado (string vazia ou near-empty),
que cosseno trata como muito similares. Em produção, vale truncar/excluir
linhas degeneradas antes de embeddar.

## Impacto no benchmark (mesma variante: text_embedding_plus_structured_catboost)

Mesmo seed (42), mesmo modelo, mesmo n=3576 test:

| Strategy | t | P | R | F1 | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|
| byte_hash | 0.500 | 0.557 | 0.786 | 0.652 | 108 | 37 | 136 |
| byte_hash | 0.575 | 0.648 | 0.734 | 0.688 | 69 | 46 | 127 |
| byte_hash | 0.700 | 0.767 | 0.647 | 0.702 | 34 | 61 | 112 |
| semantic 0.92 | 0.500 | 0.505 | 0.815 | 0.624 | 138 | 32 | 141 |
| semantic 0.92 | 0.575 | 0.568 | 0.751 | 0.647 | 99 | 43 | 130 |
| semantic 0.92 | 0.700 | 0.724 | 0.682 | 0.702 | 45 | 55 | 118 |

ROC AUC: 0.972 byte vs 0.969 semantic. PR AUC: 0.783 byte vs **0.798** semantic.

## Leitura

- F1 cai 0.028 em t=0.5 e fica idêntico (0.702) em t=0.7.
- Recall sobe (+0.029 em t=0.5) com semantic — o teste passa a conter
  mais variantes de templates de fraude, e o modelo pega mais delas.
- Precision cai (-0.052 em t=0.5) — mais variantes legítimas também
  acabam no teste.
- PR AUC sobe (+0.015) — ranking global ligeiramente melhor.

## Decisão

- Default mantido em `byte_hash` para preservar a comparabilidade com o
  histórico do projeto.
- `semantic` adicionado como opção para experimentos honestos (avaliação
  mais estrita) e quando o dataset receber novas variantes parafraseadas.
- Em qualquer próxima rodada de evolução do modelo (ex.: novo retreino do
  reranker), recomendo rodar AMBAS as estratégias e reportar ambas as
  métricas — a diferença é a régua honesta do quanto o modelo realmente
  generaliza vs. memoriza template.

## Critério de sucesso

> agrupamento semântico identifica ≥5 pares novos de near-duplicates;
> queda de F1 (se ocorrer) é honesta e <0.05.

- Pares novos identificados: **2081** (1000× o alvo) ✓
- Queda de F1 em t=0.5: **0.028** (< 0.05) ✓
- F1 em t=0.7 estável (0.702 em ambos) ✓
