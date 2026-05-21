# ML Fake Job Detector

Classificador de anúncios de emprego fraudulentos no dataset Kaggle
[`Real / Fake Job Posting Prediction`](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction),
construído sob um protocolo de avaliação honesto que evita o vazamento de
templates duplicados entre treino e teste. Treina inteiramente local em Mac
em poucos minutos, e atinge **F1 = 0.75** no split agrupado por template
(versus 0.60 do baseline híbrido inicial).

---

## Sumário

1. [TL;DR — números finais](#tldr--números-finais)
2. [O problema em 30 segundos](#o-problema-em-30-segundos)
3. [A jornada do baseline ao modelo atual](#a-jornada-do-baseline-ao-modelo-atual)
4. [Setup](#setup)
5. [Como usar](#como-usar)
6. [A arquitetura two-stage explicada](#a-arquitetura-two-stage-explicada)
7. [Por que grouped_template](#por-que-grouped_template)
8. [Engenharia de features](#engenharia-de-features)
9. [Todas as variantes disponíveis](#todas-as-variantes-disponíveis)
10. [Operating points: que threshold usar](#operating-points-que-threshold-usar)
11. [Onde o modelo ainda erra](#onde-o-modelo-ainda-erra)
12. [Estrutura do projeto](#estrutura-do-projeto)
13. [Reproduzindo o benchmark](#reproduzindo-o-benchmark)
14. [Documentos de experimento](#documentos-de-experimento)

---

## TL;DR — números finais

**Conjunto de teste:** 3 576 anúncios · 173 fraudes (4.84%) · 3 403 legítimos

### Benchmark principal (grouped_template)

| Variante | Threshold | Precision | Recall | F1 | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|
| `..._catboost_plus_reranker` | **0.575** | **0.826** | 0.688 | **0.751** | **25** | 54 | 119 |
| `..._catboost_plus_reranker` | 0.500 | 0.807 | 0.699 | 0.749 | 29 | 52 | 121 |
| `text_embedding_plus_structured_catboost` | 0.725 | 0.803 | 0.636 | 0.710 | 27 | 63 | 110 |
| `text_embedding_plus_structured_catboost` | 0.500 | 0.557 | 0.786 | 0.652 | 108 | 37 | 136 |
| `structured_catboost` (baseline) | 0.500 | 0.383 | 0.786 | 0.515 | 219 | 37 | 136 |

**Ranking absoluto:** ROC AUC `0.972` · PR AUC `0.783` · Top-50 precision `1.00` · Top-100 precision `0.94`

**Custo computacional (Mac Apple Silicon, embeddings cacheados):**
stage 1 ~30s · stage 2 fine-tune ~150s · inferência em 3 576 anúncios ~30s

### Antes e depois

|  | Baseline inicial | Final (two-stage) | Δ |
|---|---:|---:|---:|
| Falsos positivos | 146 | **25** | **−83%** |
| Falsos negativos | 36 | 54 | +50% |
| Erros totais | 182 | **79** | **−57%** |
| Precision | 48.4% | **82.6%** | +34 pp |
| F1 | 0.601 | **0.751** | +0.150 |

O preço de subir precision tão agressivamente foi 18 fraudes adicionais
escapando. Em qualquer fluxo onde revisão humana é cara, esse trade-off
vale muito a pena. Se prioridade for recall máximo, use o threshold mais
baixo (ver [Operating points](#operating-points-que-threshold-usar)).

---

## O problema em 30 segundos

O dataset Kaggle tem ~17 880 anúncios de emprego, ~4.8% rotulados como
fraudulentos. O desafio é binário (`fraudulent ∈ {0, 1}`), mas a fraude tem
características adversariais: anúncios maliciosos podem mimetizar
templates corporativos legítimos, e anúncios legítimos de pequenas empresas
muitas vezes parecem "scammy" por falta de metadata (sem logo, sem perfil
de empresa, descrição curta).

Dois problemas estruturais agravam a avaliação:

1. **Templates duplicados** — uma única empresa fraudulenta posta o mesmo
   anúncio em N cidades. Random split coloca cópias em treino *e* teste,
   inflando métricas. Resolvemos com `grouped_template` split.
2. **Label noise** — há indícios fortes de que ~5–15% dos rótulos no dataset
   estão errados (placeholders rotulados como fraude, anúncios canônicos de
   scam rotulados como legítimos). Documentado em
   [`artifacts/audit/audit_summary.md`](artifacts/audit/audit_summary.md).

---

## A jornada do baseline ao modelo atual

O projeto evoluiu em seis fases, cada uma documentada com experimento e
resultados em `artifacts/audit/*.md`:

### Fase 0 — Audit de labels + threshold tuning

Antes de mexer no modelo, validamos as duas suposições mais baratas: (a) os
labels estão corretos? (b) o threshold padrão 0.5 está calibrado? Audit
manual em 50 candidatos de borda confirmou hipóteses de label noise
(`artifacts/audit/audit_candidates.csv`). Threshold sweep mostrou F1 ótimo
em t=0.675 (ganho de +0.09 só calibrando).

### Fase 1 — Features de scam pattern e densidade textual

O baseline dependia demais de `company_profile_missing` (feature #1 em
importância). Anúncios legítimos sem perfil de empresa eram massacrados.
Adicionamos 10 features novas em `structured_features.py`: contagens de
URLs/emails/phones redactados, contadores de marcadores scammy ("no skills
required", "easy money"), de jargão profissional ("GAAP", "ETL",
"hydrogeology"), e densidade textual. Resultado: FPs caíram 146 → 108 em
t=0.5, e `company_profile_missing` saiu de #1 para #4 em importância.

### Fase 2 — Sample weighting cluster-aware (NEGATIVO documentado)

Tentamos reduzir o peso de templates massivos no treino para forçar
generalização. Resultado: piorou levemente. 79.7% do treino já é singleton,
então reduzir o peso dos clusters grandes apagou o sinal "template repetido
em várias cidades = fraude WFH" (exatamente o padrão Cartwright que é nosso
maior bottleneck). Default mantido em `False`, código preservado.
Detalhes em [`cluster_weighting_experiment.md`](artifacts/audit/cluster_weighting_experiment.md).

### Fase 3 — Cross-encoder reranker (a virada)

A análise da curva mostrou que **100% dos FPs caíam entre prob 0.50 e 0.81**
e **100% dos FNs entre 0.025 e 0.45**. O modelo era um ranker excelente
mas hesitava na faixa cinza. Solução: stage 2 = `cross-encoder/ms-marco-MiniLM-L-6-v2`
fine-tunado **apenas** nos exemplos do training set cuja probabilidade
stage-1 caiu em `[0.35, 0.80]`. Roda em inferência só na mesma faixa.

Resultado: F1 saltou de 0.65 → 0.75 a t=0.5; FPs despencaram de 108 → 29.
Detalhes em [`reranker_experiment.md`](artifacts/audit/reranker_experiment.md).

### Fase 4 — Grouping semântico

O byte-hash atual usa `title + 300 chars descrição + 120 chars perfil`.
Isso perde paráfrases — exemplo concreto: o template Sydney "Casual/Part-Time"
caía em 2 grupos diferentes porque os primeiros 300 chars eram levemente
distintos. Adicionamos `grouping_strategy=semantic`: cosseno ≥ 0.92 sobre
embedding(title + first 500 chars description) + union-find. Encontra
+2 081 pares de near-duplicates que o hash perdia. F1 cai 0.028 em t=0.5
(avaliação mais estrita, mais honesta). Default mantido em `byte_hash` para
comparabilidade. Detalhes em
[`semantic_grouping_experiment.md`](artifacts/audit/semantic_grouping_experiment.md).

### Fase 5 — Cleanup e documentação

Removemos 257 linhas de dead code (`catboost_experiment.py` e
`catboost_compare.py` que duplicavam o `StructuredCatBoostFraudModel`),
48 MB de junk versionado, consolidamos `.gitignore`. Documentado em
[`architecture_review.md`](artifacts/audit/architecture_review.md).

---

## Setup

Requer **Python 3.12+** (testado em 3.14).

### Opção rápida (recomendada): `uv`

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

### Opção tradicional: `venv` + `pip`

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Dependências principais:** `pandas`, `scikit-learn`, `catboost`,
`sentence-transformers`, `datasets`, `accelerate`, `kagglehub`.

### Dataset

Na primeira execução, o `train.py` baixa o dataset automaticamente via
`kagglehub`. Se preferir manual, baixe o CSV de
[`shivamb/real-or-fake-fake-jobposting-prediction`](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
e coloque na raiz do projeto como `fake_job_postings.csv`, ou aponte
qualquer outro caminho via `--data /caminho/arquivo.csv`.

---

## Como usar

### Treinar o modelo de produção (stage 1 + reranker)

```bash
python train.py --model-variant text_embedding_plus_structured_catboost_plus_reranker
```

Tempo: ~3 minutos no Mac (Apple Silicon, embeddings cacheados).
Saída: `artifacts/model.joblib` + `artifacts/metrics.json`.

### Treinar só o stage 1 (mais rápido, sem cross-encoder)

```bash
python train.py
# default = text_embedding_plus_structured_catboost
```

Tempo: ~30 segundos.

### Gerar curva PR e operating points

```bash
python experiments/threshold_report.py \
  --model-variant text_embedding_plus_structured_catboost_plus_reranker \
  --output artifacts/reports/threshold_report_two_stage.json
```

Reporta o threshold ótimo para F1, F0.5, F2; threshold necessário para
precision ≥ 0.6/0.7/0.8/0.9 com recall máximo; quebra de métricas por
tamanho de cluster de template.

### Prever em novos dados

```bash
python predict.py --input fake_job_postings.csv --output artifacts/predictions.csv
```

Adiciona colunas `fraud_probability` e `predicted_fraudulent`.

### Comparar todas as variantes

```bash
python experiments/benchmark_variants.py
```

Treina e avalia todas as variantes em ambos os splits (random e
grouped_template). Demora ~10 minutos.

### Gerar relatório de erros para análise por LLM

```bash
python experiments/error_report_for_llm.py
```

Saída em `artifacts/reports/llm_error_report.json` (estatísticas agregadas)
e `llm_error_examples.jsonl` (exemplos individuais). Esse relatório
alimentou todo o ciclo de evolução documentado em `artifacts/audit/*.md`.

---

## A arquitetura two-stage explicada

```
┌────────────────────────────────────────────────────────────────┐
│ Input: anúncio de emprego (title, description, requirements,  │
│        benefits, company_profile, location, salary, ...)      │
└─────────────────────────┬──────────────────────────────────────┘
                          │
              ┌───────────▼────────────┐
              │ Stage 1: CatBoost      │
              │ híbrido                │
              │                        │
              │ Features:              │
              │  • estruturadas (34)   │
              │  • missingness (12)    │
              │  • scam patterns (10)  │
              │  • MiniLM embedding    │
              │    do texto (384 dim)  │
              └───────────┬────────────┘
                          │
                  prob ∈ [0, 1]
                          │
              ┌───────────▼────────────┐
              │  Faixa cinza?          │
              │  prob ∈ [0.35, 0.80]?  │
              └─────┬───────────┬──────┘
                não │           │ sim
                    │           │
                    │     ┌─────▼──────────────┐
                    │     │ Stage 2:           │
                    │     │ CrossEncoder MiniLM│
                    │     │ fine-tunado na     │
                    │     │ faixa cinza        │
                    │     │ (~22M params)      │
                    │     │                    │
                    │     │ Input: instruction │
                    │     │  + title + texto   │
                    │     │  truncado em 1600c │
                    │     └─────┬──────────────┘
                    │           │
                    │           ▼
                    │     prob recalibrada
                    │           │
                    └─────┬─────┘
                          │
                          ▼
                  prob final ∈ [0, 1]
```

**Por que two-stage funciona aqui:**

Stage 1 acerta a maioria absoluta dos casos com alta confiança:
- 100% dos top-50 ranqueados são fraude real
- 92% dos top-100 são fraude real

O problema é a fronteira: stage 1 fica indeciso quando o sinal estrutural
(metadata) conflita com o sinal textual. Stage 2 atende apenas essa fatia
(~6.7% do tráfego) e julga *só com base no texto*, sem o viés de
"missingness = fraude" que dominava stage 1.

**Por que MiniLM e não um LLM maior:**

MiniLM cross-encoder tem ~22M params, treina em 150s no Mac, e tem
performance comparável a modelos 10× maiores em tarefas de
classificação binária com poucos exemplos. Modelos maiores seriam
overkill para um regime de 678 exemplos de treino.

---

## Por que `grouped_template`

O dataset tem uma estrutura adversarial específica para esse problema: a
mesma fraude é re-postada em múltiplas cidades com pequenas variações.
Exemplo concreto encontrado no audit:

> **Cluster Cartwright Property Management** (group_id `d6d5d05f...`):
> sete anúncios para "Customer Service Representative" com a descrição
> idêntica de 406 caracteres, variando apenas a cidade (Columbus, Phoenix,
> Atlanta, NY, LA, Philadelphia, Charlotte). Todos rotulados como fraude.

Se random split colocar 5 dessas cópias no treino e 2 no teste, o modelo
**não está generalizando** — está reconhecendo um molde memorizado.
`grouped_template` força todas as 7 para o mesmo lado do split.

### As duas estratégias de grouping disponíveis

```python
# Default — rápido, conservador
TrainingConfig(grouping_strategy="byte_hash")

# Mais estrito — pega paráfrases que o hash perde
TrainingConfig(grouping_strategy="semantic",
               semantic_grouping_threshold=0.92)
```

- **byte_hash**: hash SHA1 de `title normalizado + first 300 chars
  description + first 120 chars company_profile`. Captura cópias literais.
- **semantic**: byte_hash + união semântica via cosseno ≥ 0.92 sobre
  embedding(title + descrição). Captura paráfrases. Identifica +2 081 pares
  novos no Kaggle dataset.

Detalhes do trade-off entre os dois em
[`semantic_grouping_experiment.md`](artifacts/audit/semantic_grouping_experiment.md).

---

## Engenharia de features

Total: ~58 features estruturadas + 384 dimensões do embedding MiniLM.

### Features estruturadas originais (24)

- Binárias do dataset: `telecommuting`, `has_company_logo`, `has_questions`
- Categóricas: `location`, `department`, `employment_type`,
  `required_experience`, `required_education`, `industry`, `function`
- Salary parsing: `has_salary_range`, `salary_min`, `salary_max`,
  `salary_span`
- Comprimentos textuais: `*_len` para title/profile/description/requirements/benefits
- Missingness explícita: `*_missing` para 12 colunas

### Features de scam pattern adicionadas (10) — fase 1

Em `src/fake_job_detector/structured_features.py`:

- `n_urls`, `n_emails`, `n_phones`: contagem de tokens redactados
  (`#URL_...#`, etc.) no texto combinado
- `scammy_phrase_count`: matches de padrões como `"no skills required"`,
  `"easy money"`, `"cash in on"`, `"work from home"`,
  `"part-time $X per week"`, `"dealer/applicator"`
- `pii_collection_signal`: matches de `"send your resume to"`, `"skype"`,
  `"yahoo messenger"`, `"contact via email"`
- `aggregator_signal`: matches de `"1500+ job openings"`,
  `"more openings on our website"`, `"click apply now"`
- `currency_per_unit_signal`: regex `$X per hour/day/week`
- `description_density`: caracteres por sentença na descrição
- `unique_word_ratio`: vocabulário único / total tokens (texto repetitivo
  pontua baixo)
- `professional_jargon_count`: matches de termos técnicos do nicho (GAAP,
  AutoCAD, SDLC, hydrogeology, perioperative, cGMP, ETL, kubernetes,
  QuickBooks, ...) — usado como **anti-fraud signal**

### Embedding de texto (384 dim)

Concatena `title + company_profile + description + requirements + benefits`,
encoda com `sentence-transformers/all-MiniLM-L6-v2`, normaliza L2 e injeta
diretamente como features numéricas no CatBoost. Cache local em
`artifacts/cache/` para não reembedar entre experimentos.

---

## Todas as variantes disponíveis

Todas registradas em `src/fake_job_detector/config.py::VALID_MODEL_VARIANTS`:

| Variante | O que faz | Quando usar |
|---|---|---|
| `structured_only` | LogReg sobre features tabulares | Baseline mais simples possível |
| `structured_logreg_calibrated` | LogReg + Platt scaling | Quando precisar de probabilidades calibradas |
| `structured_catboost` | CatBoost só com tabulares | Baseline forte sem custo de embeddings |
| `text_only` | TF-IDF (word + char) + LogReg | Baseline puramente textual |
| `text_embedding_logreg` | MiniLM + LogReg | Sinal textual puro com pouca complexidade |
| `text_embedding_plus_structured_catboost` | CatBoost híbrido (texto + tabular) | **Stage 1 do modelo final** |
| `text_embedding_plus_structured_catboost_plus_reranker` | Híbrido + cross-encoder na faixa cinza | **Modelo de produção** |
| `ensemble` | TF-IDF branch + estruturado branch + meta-LR | Comparação com abordagem stacking clássica |

---

## Operating points: que threshold usar

A escolha depende de quanto custa cada tipo de erro no seu fluxo:

| Caso de uso | Threshold | P | R | F1 | FP | FN | Quando escolher |
|---|---|---:|---:|---:|---:|---:|---|
| Recall máximo, revisão humana barata | 0.500 | 0.81 | 0.70 | 0.749 | 29 | 52 | Pega quase todas as fraudes; tolere alertas falsos |
| **Equilíbrio padrão** | **0.575** | **0.83** | **0.69** | **0.751** | **25** | 54 | Default recomendado se sem contexto |
| Precision favorecida | 0.700 | 0.82 | 0.65 | 0.727 | 25 | 60 | Quando cada FP custa caro (ex.: bloqueio automático) |
| Precision quase perfeita | 0.875 | 0.93 | 0.58 | 0.716 | 8 | 72 | Bloqueio sem revisão; perda de ~4 em 10 fraudes |
| Top-N apenas | — | 1.00 | — | — | 0 | — | Top-50 ranqueados são 100% fraude real |

Todos os números acima são para `text_embedding_plus_structured_catboost_plus_reranker`
no grouped_template split. Curva PR completa em
[`artifacts/reports/threshold_report_two_stage.json`](artifacts/reports/threshold_report_two_stage.json).

---

## Onde o modelo ainda erra

Dos **54 FNs** finais (fraudes que escapam em t=0.575):

- **~14 do cluster Cartwright Property Management** — template WFH
  corporativo polido replicado em 7+ cidades com metadata completa
  (logo, perfil, salary range). Modelo confia em sinal estrutural; texto
  é genérico demais.
- **~3 em clusters de tamanho 3-5** — bucket pequeno onde o modelo tem
  P=R=0 absoluto. Provavelmente exige um terceiro estágio especializado em
  "template-repetition detection" cross-test.
- **~8 staffing IT corporativo** (Informatica/iSeries/Graphite/SQL BI
  Tester) — postagens que parecem 100% legítimas estruturalmente
  (consultoria, contrato, full requirements), mas são coleta de currículo.
  Difícil sem sinal de reputação de empresa.
- **Restantes** distribuídos em fraudes individuais bem mascaradas.

Dos **25 FPs** finais:

- Maioria absoluta são legítimos pequenos com texto técnico real mas
  metadata incompleta (Geologist, Draftsman, Accounting Professional). O
  scam_patterns + jargon features já reduziram bastante esse bucket, mas
  alguns ainda passam.

### Hipóteses para o que viria numa v3

1. **Reranker com gray zone mais larga** (`[0.30, 0.85]`) para capturar os
   13 FNs que ficam abaixo de 0.35 hoje.
2. **Cluster-repetition feature**: contar quantos anúncios no dataset têm
   título + descrição semanticamente idênticas. Templates replicados em
   N cidades viram feature explícita.
3. **Audit completo** (não só dos 50 candidatos) — se realmente houver
   10-15% de label noise como o sample sugere, retreinar com labels
   limpos pode mover métricas mais que qualquer mudança arquitetural.

---

## Estrutura do projeto

```
ml-fake-job-detector/
├── README.md                           ← este arquivo
├── requirements.txt
├── train.py / predict.py               entry points finos
│
├── src/fake_job_detector/
│   ├── config.py                       TrainingConfig + variantes válidas
│   ├── data.py                         leitura do CSV + fallback kagglehub
│   ├── grouping.py                     byte_hash + semantic + cluster weights
│   ├── split.py                        random + StratifiedGroupKFold
│   ├── structured_features.py          tabular + missingness + scam patterns
│   ├── features.py                     pipeline TF-IDF para variantes legacy
│   ├── embeddings.py                   MiniLM com cache local em disco
│   ├── reranker.py                     CrossEncoder stage 2
│   ├── model.py                        todas as variantes + factory
│   ├── evaluation.py                   métricas agregadas
│   ├── artifacts.py                    persistência joblib
│   ├── train_cli.py                    CLI de treino
│   └── predict_cli.py                  CLI de inferência
│
├── experiments/
│   ├── benchmark_variants.py           compara todas as variantes
│   ├── threshold_report.py             PR curve + operating points
│   ├── error_report_for_llm.py         JSON/JSONL para análise por LLM
│   └── build_audit_set.py              extrai candidatos a audit manual
│
├── artifacts/                          (parcialmente versionado)
│   ├── audit/                          ← documentos de experimento
│   │   ├── audit_candidates.csv        (50 casos para revisão humana)
│   │   ├── audit_summary.md
│   │   ├── architecture_review.md
│   │   ├── cluster_weighting_experiment.md
│   │   ├── reranker_experiment.md
│   │   └── semantic_grouping_experiment.md
│   ├── reports/                        ← outputs reprodutíveis
│   │   ├── llm_error_report.json       (estatísticas agregadas de erro)
│   │   ├── llm_error_examples.jsonl    (exemplos individuais)
│   │   ├── threshold_report.json       (PR curve stage 1)
│   │   └── threshold_report_two_stage.json
│   ├── cache/                          (embeddings cacheados — gitignored)
│   ├── model.joblib                    (modelo treinado — gitignored)
│   └── metrics.json                    (métricas — gitignored)
│
├── data/raw/                           (CSVs grandes — gitignored)
└── slides/ml-training-slides.html      apresentação do projeto
```

---

## Reproduzindo o benchmark

Comando completo do zero até as métricas finais:

```bash
# 1. Setup
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt

# 2. Treino do modelo de produção (~3 min)
python train.py --model-variant text_embedding_plus_structured_catboost_plus_reranker

# 3. Threshold report completo (~3 min, treina de novo)
python experiments/threshold_report.py \
  --model-variant text_embedding_plus_structured_catboost_plus_reranker \
  --output artifacts/reports/threshold_report_two_stage.json

# 4. Inspecionar
cat artifacts/metrics.json | python -m json.tool
cat artifacts/reports/threshold_report_two_stage.json | python -m json.tool | head -60
```

Todos os experimentos usam `random_state=42` e
`StratifiedGroupKFold(n_splits=5)` — resultados são determinísticos modulo
não-determinismo do PyTorch em MPS (pode haver variação de 1-2 anúncios
em FPs/FNs entre execuções no Mac).

### Para validar honestidade do split

Rode também com semantic grouping:

```python
from dataclasses import replace
from src.fake_job_detector.config import TrainingConfig
cfg = replace(TrainingConfig(), grouping_strategy="semantic")
# ... treine com cfg, métricas serão mais conservadoras
```

Diferenças esperadas estão documentadas em
[`semantic_grouping_experiment.md`](artifacts/audit/semantic_grouping_experiment.md).

---

## Documentos de experimento

Cada fase de evolução do projeto tem um documento próprio com hipótese,
implementação, números e decisão tomada. Leia na ordem para entender o
caminho percorrido:

1. [`audit_summary.md`](artifacts/audit/audit_summary.md) — auditoria de
   labels nos clusters de borda
2. [`cluster_weighting_experiment.md`](artifacts/audit/cluster_weighting_experiment.md)
   — experimento negativo de sample weighting
3. [`reranker_experiment.md`](artifacts/audit/reranker_experiment.md) — a
   virada com cross-encoder stage 2
4. [`semantic_grouping_experiment.md`](artifacts/audit/semantic_grouping_experiment.md)
   — agrupamento semântico vs hash
5. [`architecture_review.md`](artifacts/audit/architecture_review.md) — o
   cleanup final

Relatórios brutos das predições e erros (input para análises futuras por
LLM):

- [`artifacts/reports/llm_error_report.json`](artifacts/reports/llm_error_report.json)
- [`artifacts/reports/llm_error_examples.jsonl`](artifacts/reports/llm_error_examples.jsonl)
- [`artifacts/reports/threshold_report.json`](artifacts/reports/threshold_report.json)
- [`artifacts/reports/threshold_report_two_stage.json`](artifacts/reports/threshold_report_two_stage.json)

---

## Licença e crédito

Projeto pessoal de aprendizado/portfólio. Dataset por
[`shivamb`](https://www.kaggle.com/shivamb) no Kaggle. Modelos base:
[`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
e
[`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2).
