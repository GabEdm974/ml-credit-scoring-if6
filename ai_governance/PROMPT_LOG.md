# PROMPT_LOG - High-stakes AI interactions (4-6 entries, at least 1 per student)

Rules: log only the prompts that drove an important decision (leakage prevention, statistical tests / assumptions,
model selection, hyper-parameters, metrics). For each entry, show how the prompt was **constrained**
(data schema, leakage boundaries, assumptions to check, fallback).

---

## Entry 1 - Topic, dataset and project skeleton (Gabriel Edmond)
- **Date:** 2026-12-07 - **Tool:** Claude (claude.ai)
- **Decision area:** Topic choice, feature engineering & data-leakage prevention
- **Prompts (summary):** asked for concrete finance project ideas; chose credit-default prediction on *Give Me Some Credit*;
  asked the AI to build the project skeleton (folder structure required by the brief, EDA / baseline / advanced-model notebooks).
- **Constraints given or accepted:** target `SeriousDlqin2yrs` (~7 % positives); stratified hold-out split before any
  preprocessing; all cleaning, imputation, scaling and SMOTE inside a Pipeline fitted on training folds only;
  no accuracy as success metric.
- **AI output (summary):** `src/preprocessing.py` (cleaner, train-quantile capping, median imputation) and 3 notebook templates.
- **Our verification / changes:** ran the notebooks on the real data; the EDA showed that `DebtRatio` is a debt amount when
  income is missing or 0/1, which the AI cleaner ignored -> fixed in v0.2 (see `AI_AUDIT.md`, flaw 2).
  Weakness of this entry: the first prompts were under-specified ("build the project"); later prompts name the schema and leakage rules.

## Entry 2 - Data preparation & baseline (Ayyoub Benqasim)
- **Decision area:** preprocessing choices / baseline calibration
- **Prompt:** _to be written by Ayyoub: the exact prompt you used, with its constraints_
- **AI output:** _..._
- **Our verification / changes:** _..._

## Entry 3 - Advanced models & hyper-parameters (Hugo Dussart)
- **Decision area:** model selection, hyper-parameter search, imbalance handling (SMOTE vs class weights)
- **Prompt:** _to be written by Hugo_
- **AI output:** _..._
- **Our verification / changes:** _..._

## Entry 4 - Metrics, threshold & statistical assumptions (Arthur Vanlaeres)
- **Decision area:** metric choice, cost-based threshold, collinearity of the late-payment counters
- **Prompt:** _to be written by Arthur_
- **AI output:** _..._
- **Our verification / changes:** _..._
