# AI_AUDIT - "Catch & Correct" report (at least 4 real flaws, at least 1 per student)

Only document flaws you actually found and fixed. "The AI made zero errors" scores 0/5.

## Flaw 1 - Nested pipeline rejected by imbalanced-learn (found while running notebook 03)
- **Found by:** _name_
- **AI output:** the first draft put the whole preprocessing `Pipeline` as one step inside an `imblearn` `Pipeline` together with `SMOTE`.
- **Problem:** all 5 CV fits failed (`TypeError: All intermediate steps of the chain should not be Pipelines`).
  A careless "fix" would have been to apply SMOTE to the whole training set *before* cross-validation, which leaks
  synthetic copies of validation-fold defaults into the training folds and inflates the scores.
- **Fix:** preprocessing exposed as a flat list of steps (`prep_steps()`), so SMOTE stays inside the CV loop and runs on training folds only.
- **Version update:** v0.1 -> v0.2

## Flaw 2 - `DebtRatio` treated as a ratio when it is a debt amount (found during EDA, week 2)
- **Found by:** _name_
- **AI output:** the first `CreditCleaner` only capped `debt_ratio` at the train 99th percentile, assuming the column is always a ratio.
- **Problem (root cause):** when `MonthlyIncome` is missing, the median `debt_ratio` is 1,159 (vs 0.30 when income is present);
  rows with income 0 or 1 show the same pattern (2,239 rows, median 780). The column then holds a monthly debt amount,
  so the cap learned on train was 682 - a meaningless value for a ratio.
- **Fix:** `debt_ratio` set to missing when income is missing or ≤ 1; the amount kept in a new log-scaled feature
  `debt_amount_no_income`. The train cap drops from 682 to 2.0.
- **Impact:** CV ROC-AUC 0.8536 -> 0.8541 (less than one standard deviation): a correctness fix, not a performance gain.
- **Version update:** v0.2 (`notebooks/02_baseline.ipynb`, section 5)

## Flaw 3 - _title_

## Flaw 4 - _title_

---
### Where to look for flaws (checklist - verify these yourselves on the real data)
- Is any statistic (median, quantile, scaler, SMOTE) computed on data that includes the test set?
- Is the decision threshold chosen on the test set?
- Is accuracy reported as a success metric on imbalanced data?
- Are the 96/98 codes and `age == 0` really handled, and do the EDA numbers match the claims in the markdown?
- Do the cited papers exist and say what the notebook claims?
