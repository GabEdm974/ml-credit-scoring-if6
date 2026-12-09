"""Build the player-season table used by every notebook and by the app.

One row = one player in one season (e.g. season 2023 = Aug 2023 -> May 2024).
Features  = what the player did DURING that season (+ the previous season) and who he is.
Target    = his Transfermarkt market value published just AFTER the season
            (first valuation between 1 June and 31 December of the next year).

No market-value information is used as a feature: the model estimates a
"fundamental" value from performance only, which we then compare with the
market price to spot under- and over-valued players.

Usage:  python src/build_dataset.py      (reads data/raw/*.csv, writes data/processed/)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"

# 14 European first divisions covered every season since 2012 (other leagues only appear in 2024)
CORE_LEAGUES = ["GB1", "ES1", "IT1", "L1", "FR1", "PO1", "NL1", "TR1",
                "BE1", "RU1", "GR1", "SC1", "DK1", "UKR1"]
BIG5 = ["GB1", "ES1", "IT1", "L1", "FR1"]
FIRST_SEASON, LAST_SEASON = 2012, 2025
MIN_LEAGUE_MINUTES = 450          # at least 5 full league games


def load():
    games = pd.read_csv(RAW / "games.csv", usecols=["game_id", "competition_id", "season", "competition_type"])
    games = games[games["season"].between(FIRST_SEASON, LAST_SEASON)]
    app = pd.read_csv(RAW / "appearances.csv",
                      usecols=["game_id", "player_id", "player_club_id", "competition_id",
                               "yellow_cards", "red_cards", "goals", "assists", "minutes_played"])
    app = app.merge(games[["game_id", "season", "competition_type"]], on="game_id", how="inner")
    return games, app


def season_stats(app):
    """Aggregate appearances per player-season."""
    app = app.copy()
    app["is_league"] = app["competition_type"].eq("domestic_league")
    app["is_europe"] = app["competition_type"].eq("international_cup")
    app["league_minutes"] = app["minutes_played"].where(app["is_league"], 0)
    app["europe_minutes"] = app["minutes_played"].where(app["is_europe"], 0)
    app["full_game"] = (app["minutes_played"] >= 80) & app["is_league"]

    agg = app.groupby(["player_id", "season"]).agg(
        games=("game_id", "count"),
        minutes=("minutes_played", "sum"),
        league_minutes=("league_minutes", "sum"),
        europe_minutes=("europe_minutes", "sum"),
        league_full_games=("full_game", "sum"),
        goals=("goals", "sum"),
        assists=("assists", "sum"),
        yellow_cards=("yellow_cards", "sum"),
        red_cards=("red_cards", "sum"),
    ).reset_index()

    # main club = club with the most league minutes that season, and its league
    lg = app[app["is_league"]].groupby(["player_id", "season", "player_club_id", "competition_id"])["minutes_played"].sum()
    lg = lg.reset_index().sort_values("minutes_played", ascending=False).drop_duplicates(["player_id", "season"])
    lg = lg.rename(columns={"player_club_id": "club_id", "competition_id": "league"}).drop(columns="minutes_played")
    return agg.merge(lg, on=["player_id", "season"], how="inner")


def club_strength(games):
    """Win rate and goal difference per game of each club in its league, per season."""
    cg = pd.read_csv(RAW / "club_games.csv", usecols=["game_id", "club_id", "own_goals", "opponent_goals", "is_win"])
    cg = cg.merge(games[games["competition_type"] == "domestic_league"][["game_id", "season"]], on="game_id")
    cg["goal_diff"] = cg["own_goals"] - cg["opponent_goals"]
    return (cg.groupby(["club_id", "season"])
              .agg(club_win_rate=("is_win", "mean"), club_goal_diff_pg=("goal_diff", "mean"))
              .reset_index())


def add_target(df):
    """First market value published between 1 June and 31 December after the season."""
    v = pd.read_csv(RAW / "player_valuations.csv", usecols=["player_id", "date", "market_value_in_eur"],
                    parse_dates=["date"])
    v = v.sort_values("date")
    v["target_season"] = np.where(v["date"].dt.month >= 6, v["date"].dt.year - 1, np.nan)
    v = v.dropna(subset=["target_season"]).astype({"target_season": int})
    first = v.drop_duplicates(["player_id", "target_season"], keep="first")
    first = first.rename(columns={"target_season": "season", "market_value_in_eur": "market_value",
                                  "date": "value_date"})
    df = df.merge(first[["player_id", "season", "market_value", "value_date"]], on=["player_id", "season"], how="left")

    # latest known value (used only by the app for the current season, never as a feature)
    latest = v.drop_duplicates("player_id", keep="last")[["player_id", "market_value_in_eur", "date"]]
    latest = latest.rename(columns={"market_value_in_eur": "latest_market_value", "date": "latest_value_date"})
    return df.merge(latest, on="player_id", how="left")


def build():
    games, app = load()
    df = season_stats(app)
    df = df[df["league"].isin(CORE_LEAGUES)]

    # previous-season performance (lag features)
    lag_cols = ["minutes", "league_minutes", "goals", "assists", "games"]
    prev = df[["player_id", "season"] + lag_cols].copy()
    prev["season"] += 1
    df = df.merge(prev.rename(columns={c: f"prev_{c}" for c in lag_cols}), on=["player_id", "season"], how="left")
    for c in lag_cols:
        df[f"prev_{c}"] = df[f"prev_{c}"].fillna(0)

    df = df.merge(club_strength(games), on=["club_id", "season"], how="left")

    players = pd.read_csv(RAW / "players.csv",
                          usecols=["player_id", "name", "date_of_birth", "position", "sub_position", "foot",
                                   "height_in_cm", "country_of_citizenship", "image_url"],
                          parse_dates=["date_of_birth"])
    df = df.merge(players, on="player_id", how="left")
    clubs = pd.read_csv(RAW / "clubs.csv", usecols=["club_id", "name"]).rename(columns={"name": "club_name"})
    df = df.merge(clubs, on="club_id", how="left")

    # age on 1 January in the middle of the season
    mid = pd.to_datetime(df["season"].astype(str) + "-12-31") + pd.Timedelta(days=1)
    df["age"] = (mid - df["date_of_birth"]).dt.days / 365.25

    # per-90 rates and share of available league minutes
    per90 = df["minutes"].clip(lower=1) / 90
    df["goals_p90"] = df["goals"] / per90
    df["assists_p90"] = df["assists"] / per90
    df["big5"] = df["league"].isin(BIG5).astype(int)
    df["plays_europe"] = (df["europe_minutes"] > 0).astype(int)

    df = df[(df["league_minutes"] >= MIN_LEAGUE_MINUTES) & df["position"].isin(
        ["Goalkeeper", "Defender", "Midfield", "Attack"])]
    df = add_target(df)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "player_seasons.csv", index=False)
    return df


if __name__ == "__main__":
    d = build()
    print(d.shape)
    print(d.groupby("season")["market_value"].agg(["size", "count", "median"]))
