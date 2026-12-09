# PROMPT_LOG – High-stakes AI interactions (4–6 entries, at least 1 per student)

For each entry: the decision area, the prompt and its constraints, what the AI produced, and how we verified or changed it.

---

## Entry 1 – Topic and target definition (Gabriel Edmond)
- **Date:** 2026-12-09 – **Tool:** Claude
- **Decision area:** problem definition, leakage prevention
- **Prompt (summary):** our first topic (credit default) was judged too classic; asked for more original finance-related
  topics with public data and an app deliverable by Friday; chose "Moneyball" (performance-based player valuation).
- **Constraints given or accepted:** one row per player-season; features only from the season's own matches and the
  previous season; target = market value published *after* the season; **no market-value feature**; temporal split.
- **AI output (summary):** `src/build_dataset.py`, `src/features.py`, three notebooks, `app/app.py`.
- **Our verification / changes:** checked that the 2025/26 season has no post-season valuation yet and is excluded from
  training; checked the bias column per model, which revealed the inflation problem (AI_AUDIT flaw 1).
- **Weakness of this entry:** the first request was under-specified ("give me other ideas"); the constraints above were
  added afterwards.

## Entry 2 – Data preparation and split (Ayyoub Benqasim)
- **Decision area:** feature engineering, temporal split, baseline
- **Prompt:** _to be written by Ayyoub_
- **AI output:** _..._
- **Our verification / changes:** _..._

## Entry 3 – Model selection and tuning (Hugo Dussart)
- **Decision area:** XGBoost hyper-parameters, detrending, back-test design
- **Prompt:** _to be written by Hugo_
- **AI output:** _..._
- **Our verification / changes:** _..._

## Entry 4 – Application and interpretation (Arthur Vanlaeres)
- **Decision area:** what the app claims (verdict thresholds, limits shown to the user)
- **Prompt:** _to be written by Arthur_
- **AI output:** _..._
- **Our verification / changes:** _..._
