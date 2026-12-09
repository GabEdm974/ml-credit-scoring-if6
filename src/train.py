"""Train the final model and score the current season for the app.

- Final model: detrended XGBoost (best on the validation season, see notebook 03),
  refit on every labelled season (2012/13 -> 2024/25).
- Scores season 2025/26: predicted fundamental value vs latest known market value.
Outputs: models/moneyball_xgb.joblib, data/processed/app_players.csv, models/metrics.json
"""
import json

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from features import (APP_SEASON, FEATURES, RANDOM_STATE, ROOT, Detrended, load, make_preprocessor, scores,
                      split)

PARAMS = dict(n_estimators=800, learning_rate=0.03, max_depth=8, subsample=0.8, colsample_bytree=0.8,
              n_jobs=-1, random_state=RANDOM_STATE)


def model():
    return Detrended(Pipeline([("prep", make_preprocessor(scale=False)), ("model", XGBRegressor(**PARAMS))]))


def main():
    df = load()
    train, valid, test = split(df)

    # honest test score (trained without the test season) - reported in the app
    trva = pd.concat([train, valid])
    m_eval = model().fit(trva[FEATURES], trva["log_value"])
    metrics = scores(test["log_value"], m_eval.predict(test[FEATURES]))

    # final model on every labelled season
    lab = pd.concat([train, valid, test])
    final = model().fit(lab[FEATURES], lab["log_value"])
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(final, ROOT / "models" / "moneyball_xgb.joblib")
    json.dump({"test_season_2024_25": metrics, "train_rows": int(len(lab))},
              open(ROOT / "models" / "metrics.json", "w"), indent=2)

    cur = df[df["season"] == APP_SEASON].dropna(subset=["latest_market_value"]).copy()
    # only compare with a market value published during or after the season (not a stale one)
    cur = cur[cur["latest_value_date"] >= "2025-09-01"]
    cur["predicted_value"] = 10 ** final.predict(cur[FEATURES])
    cur["market_value_now"] = cur["latest_market_value"]
    cur["ratio"] = cur["predicted_value"] / cur["market_value_now"]
    keep = ["player_id", "name", "age", "position", "sub_position", "foot", "height_in_cm", "club_name", "league",
            "country_of_citizenship", "games", "minutes", "league_minutes", "europe_minutes", "goals", "assists",
            "goals_p90", "assists_p90", "club_win_rate", "market_value_now", "latest_value_date",
            "predicted_value", "ratio", "image_url"] + [c for c in FEATURES if c not in
            ["age", "position", "sub_position", "foot", "height_in_cm", "league", "games", "minutes",
             "league_minutes", "europe_minutes", "goals", "assists", "goals_p90", "assists_p90", "club_win_rate"]]
    cur[keep].to_csv(ROOT / "data" / "processed" / "app_players.csv", index=False)
    print(json.dumps(metrics, indent=2)); print(len(cur), "players scored for season", APP_SEASON)


if __name__ == "__main__":
    main()
