"""Shared definitions: features, temporal split, preprocessing, inflation trend and metrics."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "player_seasons.csv"
RANDOM_STATE = 42

NUM = ["age", "height_in_cm", "games", "minutes", "league_minutes", "europe_minutes", "league_full_games",
       "goals", "assists", "yellow_cards", "red_cards", "goals_p90", "assists_p90",
       "prev_minutes", "prev_league_minutes", "prev_goals", "prev_assists", "prev_games",
       "club_win_rate", "club_goal_diff_pg", "big5", "plays_europe", "season"]
CAT = ["position", "sub_position", "foot", "league"]
FEATURES = NUM + CAT

# Temporal split: we always predict seasons the model has never seen
TRAIN_SEASONS = range(2012, 2023)   # 2012/13 -> 2022/23
VALID_SEASON = 2023                 # 2023/24: model selection and tuning
TEST_SEASON = 2024                  # 2024/25: final, untouched evaluation
APP_SEASON = 2025                   # 2025/26: scored in the app against the latest market value


def load():
    df = pd.read_csv(DATA, parse_dates=["date_of_birth", "value_date", "latest_value_date"])
    df["log_value"] = np.log10(df["market_value"])
    return df


def split(df):
    lab = df.dropna(subset=["market_value"])
    return (lab[lab["season"].isin(TRAIN_SEASONS)], lab[lab["season"] == VALID_SEASON],
            lab[lab["season"] == TEST_SEASON])


def make_preprocessor(scale=True):
    """Median imputation (+ scaling for linear models) and one-hot encoding, fitted on train only."""
    num = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), CAT),
    ])


class Detrended(BaseEstimator, RegressorMixin):
    """Learns the market-inflation trend log10(value) ~ a + b*season on the TRAINING data,
    fits the model on the detrended target, then adds the trend back when predicting.
    Without it, tree models cannot extrapolate prices to a newer season (they under-predict)."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.b_, self.a_ = np.polyfit(X["season"], y, 1)
        self.model_ = clone(self.model).fit(X, y - self.trend(X))
        return self

    def trend(self, X):
        return self.a_ + self.b_ * X["season"].to_numpy()

    def predict(self, X):
        return self.model_.predict(X) + self.trend(X)


def scores(y_log, pred_log):
    """Metrics on log10(value) and in euros."""
    ratio = 10 ** (pred_log - y_log)
    return {
        "RMSE (log10)": float(np.sqrt(mean_squared_error(y_log, pred_log))),
        "R2 (log10)": float(r2_score(y_log, pred_log)),
        "Spearman": float(spearmanr(y_log, pred_log)[0]),
        "Median abs. % error": float(100 * np.median(np.abs(ratio - 1))),
        "Within ±50 %": float(100 * np.mean((ratio > 1 / 1.5) & (ratio < 1.5))),
        "Bias (log10)": float(np.mean(pred_log - y_log)),
    }
