"""Moneyball - performance-based valuation of football players.

Run from the project root:   streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from features import FEATURES, Detrended  # noqa: E402,F401  (Detrended needed to unpickle the model)

st.set_page_config(page_title="Moneyball - Player valuation", page_icon="⚽", layout="wide")

LEAGUES = {"GB1": "Premier League", "ES1": "LaLiga", "IT1": "Serie A", "L1": "Bundesliga", "FR1": "Ligue 1",
           "PO1": "Liga Portugal", "NL1": "Eredivisie", "TR1": "Süper Lig", "BE1": "Jupiler Pro League",
           "RU1": "Russian Premier Liga", "GR1": "Super League Greece", "SC1": "Scottish Premiership",
           "DK1": "Superliga (DK)", "UKR1": "Ukrainian Premier Liga"}


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "moneyball_xgb.joblib")


@st.cache_data
def load_players():
    d = pd.read_csv(ROOT / "data" / "processed" / "app_players.csv")
    d["league_name"] = d["league"].map(LEAGUES)
    d["label"] = d["name"] + " (" + d["club_name"].fillna("?") + ")"
    return d


def eur(x):
    return f"€{x / 1e6:,.1f}M" if x >= 1e6 else f"€{x / 1e3:,.0f}k"


def verdict(ratio):
    if ratio >= 1.5:
        return "🟢 UNDERVALUED", "The market price is well below what his performances are worth."
    if ratio <= 1 / 1.5:
        return "🔴 OVERVALUED", "The market price is well above what his performances justify."
    return "⚪ FAIR PRICE", "Market price and performance-based value agree (within ±50 %)."


model, players = load_model(), load_players()
metrics = json.load(open(ROOT / "models" / "metrics.json"))["test_season_2024_25"]

st.title("⚽ Moneyball – what is a player really worth?")
st.caption("We estimate each player's **fundamental value from his on-pitch performance only** and compare it with "
           "his Transfermarkt market value, like an analyst comparing a stock's intrinsic value with its price. "
           "Season 2025/26, 14 European leagues.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Players scored", f"{len(players):,}")
c2.metric("R² on unseen season", f"{metrics['R2 (log10)']:.3f}")
c3.metric("Median error", f"{metrics['Median abs. % error']:.0f} %")
c4.metric("Within ±50 % of market", f"{metrics['Within ±50 %']:.0f} %")

tab1, tab2, tab3, tab4 = st.tabs(["🔎 Value a player", "💰 Bargain finder", "🧪 Simulator", "📐 Method & limits"])

# ------------------------------------------------------------------ 1. value a player
with tab1:
    default = players.index[players["name"].eq("Kylian Mbappé")]
    choice = st.selectbox("Player", players["label"].sort_values(), index=None,
                          placeholder="Type a name, e.g. Mbappé, Yamal, Haaland…")
    p = players[players["label"] == choice].iloc[0] if choice else players.loc[default[0]] if len(default) else players.iloc[0]
    v, txt = verdict(p["ratio"])
    st.subheader(f"{p['name']} — {p['position']} ({p['sub_position']}), {p['age']:.0f} y.o., {p['club_name']} · {p['league_name']}")
    a, b, c = st.columns(3)
    a.metric("Market value (Transfermarkt)", eur(p["market_value_now"]), help=f"Published {p['latest_value_date']}")
    b.metric("Performance-based value (model)", eur(p["predicted_value"]),
             delta=f"{100 * (p['ratio'] - 1):+.0f} % vs market")
    c.metric("Verdict", v.split(" ", 1)[1])
    st.info(f"**{v}** — {txt}")
    s1, s2 = st.columns(2)
    s1.markdown(f"""**Season 2025/26**
- Matches: **{p['games']:.0f}** · minutes: **{p['minutes']:,.0f}** (league {p['league_minutes']:,.0f}, Europe {p['europe_minutes']:,.0f})
- Goals: **{p['goals']:.0f}** · assists: **{p['assists']:.0f}** ({p['goals_p90']:.2f} + {p['assists_p90']:.2f} per 90 min)
- Club win rate in league: **{100 * p['club_win_rate']:.0f} %**""")
    peers = players[(players["position"] == p["position"]) & (players["player_id"] != p["player_id"])]
    peers = peers.iloc[(np.log(peers["predicted_value"]) - np.log(p["predicted_value"])).abs().argsort()[:5]]
    s2.markdown("**Players with a similar performance-based value**")
    s2.dataframe(peers[["name", "club_name", "age", "predicted_value", "market_value_now"]]
                 .rename(columns={"predicted_value": "model value", "market_value_now": "market value"})
                 .style.format({"model value": eur, "market value": eur, "age": "{:.0f}"}),
                 hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ 2. bargain finder
with tab2:
    f1, f2, f3, f4 = st.columns(4)
    leagues = f1.multiselect("Leagues", sorted(players["league_name"].unique()))
    positions = f2.multiselect("Positions", ["Goalkeeper", "Defender", "Midfield", "Attack"])
    max_age = f3.slider("Max age", 17, 38, 26)
    budget = f4.slider("Budget (market value, M€)", 0.5, 100.0, (1.0, 30.0))
    q = players[(players["age"] <= max_age) & players["market_value_now"].between(budget[0] * 1e6, budget[1] * 1e6)
                & (players["minutes"] >= 900)]
    if leagues:
        q = q[q["league_name"].isin(leagues)]
    if positions:
        q = q[q["position"].isin(positions)]
    st.write(f"**{len(q)} players** match. Sorted by undervaluation (model value / market value):")
    top = q.nlargest(25, "ratio")
    st.dataframe(top[["name", "age", "position", "club_name", "league_name", "minutes", "goals", "assists",
                      "market_value_now", "predicted_value", "ratio"]]
                 .rename(columns={"league_name": "league", "market_value_now": "market value",
                                  "predicted_value": "model value", "ratio": "model / market"})
                 .style.format({"market value": eur, "model value": eur, "model / market": "×{:.2f}",
                                "age": "{:.0f}", "minutes": "{:,.0f}"}),
                 hide_index=True, use_container_width=True)
    fig = px.scatter(q, x="market_value_now", y="predicted_value", color="position", hover_name="name",
                     log_x=True, log_y=True, opacity=.6,
                     labels={"market_value_now": "Market value (€)", "predicted_value": "Model value (€)"})
    lo, hi = q[["market_value_now", "predicted_value"]].min().min(), q[["market_value_now", "predicted_value"]].max().max()
    fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="grey"))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Above the dashed line = performance worth more than the price (undervalued).")

# ------------------------------------------------------------------ 3. simulator
with tab3:
    st.write("Build a player and see how the model prices him. Untouched inputs take the median of the position.")
    i1, i2, i3 = st.columns(3)
    pos = i1.selectbox("Position", ["Attack", "Midfield", "Defender", "Goalkeeper"])
    base = players[players["position"] == pos]
    sub = i1.selectbox("Sub-position", sorted(base["sub_position"].dropna().unique()))
    league = i1.selectbox("League", list(LEAGUES), format_func=LEAGUES.get)
    age = i2.slider("Age", 17, 38, 23)
    minutes = i2.slider("Minutes played this season", 450, 5000, 2500, step=50)
    europe = i2.slider("…of which in European cups", 0, 1500, 0, step=30)
    goals = i3.slider("Goals", 0, 50, 8)
    assists = i3.slider("Assists", 0, 30, 5)
    win = i3.slider("Club league win rate (%)", 0, 100, 50) / 100
    row = base[FEATURES].median(numeric_only=True).to_dict()
    league_min = minutes - europe
    row.update(dict(position=pos, sub_position=sub, foot="right", league=league, age=age, minutes=minutes,
                    league_minutes=league_min, europe_minutes=europe, league_full_games=league_min // 90,
                    games=max(minutes // 75, 1), goals=goals, assists=assists,
                    goals_p90=goals / (minutes / 90), assists_p90=assists / (minutes / 90),
                    prev_minutes=minutes, prev_league_minutes=league_min, prev_goals=goals, prev_assists=assists,
                    prev_games=max(minutes // 75, 1), club_win_rate=win, club_goal_diff_pg=(win - .35) * 3,
                    big5=int(league in ["GB1", "ES1", "IT1", "L1", "FR1"]), plays_europe=int(europe > 0),
                    season=2025))
    value = 10 ** model.predict(pd.DataFrame([row])[FEATURES])[0]
    st.metric("Performance-based value", eur(value))
    st.caption("Assumes the previous season looked like this one.")

# ------------------------------------------------------------------ 4. method
with tab4:
    st.markdown(f"""
**Data** — *Football Data from Transfermarkt* (Kaggle, CC0): 1.9 M appearances, 656 k valuations → 65 k player-seasons,
14 European first divisions, 2012/13 → 2025/26.

**Target** — log10 of the market value published just after each season. **No price information is used as a feature**:
only performance (minutes, goals, assists, European games, club strength, previous season), age, position and league.

**Validation** — temporal split: train 2012/13–2022/23, validation 2023/24, test 2024/25 (never seen during training).

**Model** — XGBoost on a *detrended* target (market inflation removed with a trend learned on training seasons).

| Test season 2024/25 | Ridge baseline | XGBoost (final) |
|---|---|---|
| R² (log10) | 0.832 | **{metrics['R2 (log10)']:.3f}** |
| Median absolute error | 39 % | **{metrics['Median abs. % error']:.0f} %** |
| Within ±50 % of market | 49 % | **{metrics['Within ±50 %']:.0f} %** |

**Limits (honest)**
- The model does not see injuries, contract length, youth potential, marketing value or hype.
- Back-test: once age is controlled for, "undervalued" players did **not** gain more market value the following year
  (coefficient not significant, p ≈ 0.69). This is a **price reference for scouting and negotiation**, not a trading signal.
- Transfermarkt values are expert estimates, not actual transfer fees.
""")
