"""Shared data loading and preprocessing for the credit-scoring project.

Every transformer here is meant to be used INSIDE an sklearn/imblearn Pipeline,
so that all statistics (medians, caps, scaling) are learned on the training
fold only -> no data leakage into validation / test data.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TARGET = "SeriousDlqin2yrs"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "cs-training.csv"

# Short, readable names for the original Kaggle columns
RENAME = {
    "RevolvingUtilizationOfUnsecuredLines": "revolving_util",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "late_90",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89",
    "NumberOfDependents": "dependents",
}
LATE_COLS = ["late_30_59", "late_60_89", "late_90"]


def load_data(path=DATA_PATH):
    """Load cs-training.csv, drop the index column and rename features."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    return df.rename(columns=RENAME)


def split_xy(df):
    return df.drop(columns=[TARGET]), df[TARGET]


class CreditCleaner(BaseEstimator, TransformerMixin):
    """Domain cleaning + feature engineering, fitted on training data only.

    - age == 0 is impossible -> set to NaN (imputed later)
    - 96 / 98 in the 'late payment' counters are special codes, not counts -> NaN
    - add missing-value indicators for income / dependents (missingness may be informative)
    - cap heavy-tailed ratios at a quantile learned on the TRAIN fold
    - add a few interpretable engineered features
    """

    def __init__(self, cap_quantile=0.99, fix_debt_ratio=True):
        self.cap_quantile = cap_quantile
        self.fix_debt_ratio = fix_debt_ratio

    def _base(self, X):
        X = X.copy()
        X.loc[X["age"] <= 0, "age"] = np.nan
        for c in LATE_COLS:
            X.loc[X[c] >= 96, c] = np.nan
        no_income = X["monthly_income"].isna()
        X["income_missing"] = no_income.astype(int)
        X["dependents_missing"] = X["dependents"].isna().astype(int)
        if self.fix_debt_ratio:
            # v0.2 fix: when income is missing (or 0/1), DebtRatio holds a monthly DEBT AMOUNT
            # (median ~1,159 / ~780) instead of a ratio (median ~0.30). Keep the amount in its
            # own column (log scale) and treat the ratio as missing for those rows.
            ratio_invalid = no_income | (X["monthly_income"] <= 1)
            X["debt_amount_no_income"] = np.where(ratio_invalid, np.log1p(X["debt_ratio"]), 0.0)
            X.loc[ratio_invalid, "debt_ratio"] = np.nan
        return X

    def fit(self, X, y=None):
        X = self._base(X)
        self.caps_ = {c: X[c].quantile(self.cap_quantile)
                      for c in ["revolving_util", "debt_ratio", "monthly_income"]}
        self.feature_names_out_ = np.array(list(X.columns) + ["total_late", "income_per_person"])
        return self

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_

    def transform(self, X):
        X = self._base(X)
        for c, cap in self.caps_.items():
            X[c] = X[c].clip(upper=cap)
        X["total_late"] = X[LATE_COLS].sum(axis=1, min_count=1)
        X["income_per_person"] = X["monthly_income"] / (X["dependents"].fillna(0) + 1)
        return X


def prep_steps(scale=True, fix_debt_ratio=True):
    """List of (name, transformer) steps: cleaner -> median imputation -> (optional) scaling.
    Use this flat list inside an imblearn Pipeline (which refuses nested Pipelines)."""
    steps = [
        ("clean", CreditCleaner(fix_debt_ratio=fix_debt_ratio)),
        ("impute", SimpleImputer(strategy="median")),
    ]
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def make_preprocessor(scale=True, fix_debt_ratio=True):
    """Same steps wrapped in an sklearn Pipeline returning DataFrames (keeps feature names)."""
    return Pipeline(prep_steps(scale, fix_debt_ratio)).set_output(transform="pandas")


def make_synthetic(n=20000, seed=RANDOM_STATE):
    """Fake data with the SAME schema as cs-training.csv (for testing code only)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "revolving_util": rng.beta(1, 2, n) * rng.choice([1, 1, 1, 50], n),
        "age": rng.integers(21, 90, n).astype(float),
        "late_30_59": rng.poisson(0.3, n).astype(float),
        "debt_ratio": rng.lognormal(-1, 1.5, n),
        "monthly_income": rng.lognormal(8.5, 0.6, n),
        "open_credit_lines": rng.poisson(8, n).astype(float),
        "late_90": rng.poisson(0.15, n).astype(float),
        "real_estate_loans": rng.poisson(1, n).astype(float),
        "late_60_89": rng.poisson(0.1, n).astype(float),
        "dependents": rng.poisson(0.8, n).astype(float),
    })
    df.loc[rng.random(n) < 0.2, "monthly_income"] = np.nan
    df.loc[rng.random(n) < 0.03, "dependents"] = np.nan
    idx = rng.random(n) < 0.002
    df.loc[idx, LATE_COLS] = 98
    df.loc[rng.random(n) < 0.0005, "age"] = 0
    logit = (-3.2 + 1.2 * np.minimum(df["revolving_util"], 1.5) + 0.6 * np.minimum(df["late_90"], 5)
             + 0.4 * np.minimum(df["late_30_59"], 5) - 0.02 * (df["age"] - 50))
    df.insert(0, TARGET, (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))
    return df
