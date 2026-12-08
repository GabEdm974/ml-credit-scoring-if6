# Credit scoring - predicting serious delinquency (ML project, ESILV 2026)

## Setup
```bash
pip install -r requirements.txt
```
Download `cs-training.csv` from the Kaggle competition **"Give Me Some Credit"** and put it in `data/`.
(Without it the notebooks run on synthetic data with the same columns - code testing only.)

## Run order
1. `notebooks/01_eda.ipynb` - business case, data quality, imbalance, correlations
2. `notebooks/02_baseline.ipynb` - stratified split, leakage-safe pipeline, logistic-regression baseline
3. `notebooks/03_advanced_models.ipynb` - RF, XGBoost, SMOTE, MLP, soft-voting ensemble, cost-based threshold

Clean dataset (week 2): `data/processed/train_clean.csv` and `test_clean.csv`, produced by notebook 02
(preprocessing fitted on the training set only).

Shared preprocessing: `src/preprocessing.py`. Seed: `RANDOM_STATE = 42`.
