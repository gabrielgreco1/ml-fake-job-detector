# Experimento: cluster sample weighting no CatBoost

Implementado em `src/fake_job_detector/grouping.py::compute_cluster_sample_weights`
e injetado em `src/fake_job_detector/model.py::_build_sample_weights`. Controlado
pelo flag `TrainingConfig.use_cluster_weighting` (default **False** desde este
experimento).

## Hipótese original

Templates massivos (ex.: cluster Cartwright Property Management com 7 cópias)
dominariam o gradiente do CatBoost. Down-weighting via `1 / log(1 + size)`
forçaria o modelo a aprender padrões mais generalizáveis em vez de memorizar
templates.

## Resultado

Variante `text_embedding_plus_structured_catboost`, split `grouped_template`,
mesmo seed (42), avaliação em 3576 linhas de teste com 173 fraudes.

| Configuração | t | Precision | Recall | F1 | F0.5 | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Sem weighting | 0.500 | 0.5574 | 0.7861 | 0.6523 | 0.5918 | 108 | 37 | 136 |
| Com weighting | 0.500 | 0.5360 | 0.7746 | 0.6336 | 0.5712 | 116 | 39 | 134 |
| Sem weighting | 0.725 | 0.8029 | 0.6358 | 0.7097 | 0.7628 | 27  | 63 | 110 |
| Com weighting | 0.725 | 0.8045 | 0.6185 | 0.6993 | 0.7589 | 26  | 66 | 107 |

ROC AUC: 0.9719 vs 0.9705 (-0.001). PR AUC: 0.7828 vs 0.7787 (-0.004).

## Por que não funcionou

Distribuição de pesos no treino (14304 linhas):

- min=0.246, mediana=1.443, max=1.443
- **79.7%** dos exemplos de treino são singletons (group size = 1) e levam
  peso 1.443.
- Grandes clusters (size ~7, ex.: Cartwright análogos no treino) levam peso
  ~0.48; nenhum chega ao floor (0.2) porque o maior cluster do treino tem ~10
  cópias.
- O gradiente já era dominado por singletons. Reduzir o peso dos clusters
  grandes apagou justamente o sinal "template repetido em várias cidades =
  fraude WFH" — exatamente o padrão Cartwright que é nosso bottleneck atual.

Quebra por tamanho de cluster no teste, com weighting on, t=0.725:

| Bucket | n | pos_rate | P | R | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| singletons | 2850 | 0.045 | 0.764 | 0.633 | 81 | 25 | 47 |
| size 2 | 256 | 0.055 | 0.923 | 0.857 | 12 | 1 | 2 |
| size 3-5 | 36 | 0.083 | 0.000 | 0.000 | 0 | 0 | 3 |
| size 6+ | 434 | 0.065 | **1.000** | **0.500** | 14 | 0 | 14 |

Comparando com o run sem weighting (relatório `threshold_report.json`):
em `size 6+` o recall era 0.571; com weighting caiu para 0.500. Confirma a
hipótese de que o peso menor para clusters grandes prejudica recall onde
mais precisaríamos dele.

## Decisão

- Default mudou para `use_cluster_weighting=False`.
- Código mantido em `grouping.py` e `model.py` para experimentação futura
  (ex.: se o dataset receber muitos near-duplicates legítimos, o trade-off
  pode inverter).
- Possível próxima iteração: **inverter** o peso (uplift de clusters
  grandes), tratando "template repetido" como feature de risco. Mas isso é
  arriscado se houver clusters grandes legítimos (aggregators) — precisa
  audit prévio.

## Bottleneck que sobra para esta linha de ataque

O bucket `size 3-5` (3 fraudes, 36 anúncios) tem P=R=0 em qualquer
configuração testada — o modelo passa direto. É um conjunto pequeno demais
para sample weighting resolver; mais provável que cross-encoder reranker
(task #5) seja o ataque certo aqui.
