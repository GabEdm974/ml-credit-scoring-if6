"""Moneyball - performance-based valuation of football players.

Run from the project root:   streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from features import CAT, FEATURES, Detrended  # noqa: E402,F401  (Detrended needed to unpickle the model)

st.set_page_config(page_title="Moneyball - Player valuation", page_icon="⚽", layout="wide")

LEAGUES = {"GB1": "Premier League", "ES1": "LaLiga", "IT1": "Serie A", "L1": "Bundesliga", "FR1": "Ligue 1",
           "PO1": "Liga Portugal", "NL1": "Eredivisie", "TR1": "Süper Lig", "BE1": "Jupiler Pro League",
           "RU1": "Russian Premier Liga", "GR1": "Super League Greece", "SC1": "Scottish Premiership",
           "DK1": "Superliga (DK)", "UKR1": "Ukrainian Premier Liga"}
BIG5 = ["GB1", "ES1", "IT1", "L1", "FR1"]
GREEN, RED, GREY, BLUE = "#2e9e5b", "#d64545", "#8a8f98", "#3b7dd8"

# Readable groups of features for the "why this value" breakdown
GROUPS = {
    "League level": ["league", "big5"],
    "Age": ["age"],
    "Playing time": ["games", "minutes", "league_minutes", "league_full_games",
                     "prev_minutes", "prev_league_minutes", "prev_games"],
    "Goals & assists": ["goals", "assists", "goals_p90", "assists_p90", "prev_goals", "prev_assists"],
    "Club strength": ["club_win_rate", "club_goal_diff_pg"],
    "European cups": ["europe_minutes", "plays_europe"],
    "Profile (position, foot, height)": ["position", "sub_position", "foot", "height_in_cm"],
    "Discipline": ["yellow_cards", "red_cards"],
}

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #0f3d2e 0%, #14532d 55%, #1f6f43 100%); border-radius: 18px;
       padding: 1.6rem 2rem; color: #fff; margin-bottom: 1.2rem;}
.hero h1 {color: #fff; font-size: 2.2rem; margin: 0 0 .3rem 0; padding: 0;}
.hero p {color: #d7eadf; margin: 0; font-size: 1.02rem;}
.kpi {border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: .9rem 1.1rem; height: 100%;}
.kpi .v {font-size: 1.7rem; font-weight: 700;}
.kpi .l {font-size: .85rem; opacity: .75;}
.card {border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: 1rem 1.2rem;}
.card .l {font-size: .85rem; opacity: .75;}
.card .v {font-size: 1.9rem; font-weight: 700; line-height: 1.2;}
.badge {display: inline-block; padding: .35rem .9rem; border-radius: 999px; font-weight: 700; color: #fff;
        font-size: 1.05rem; letter-spacing: .03em;}
.player-h {font-size: 1.6rem; font-weight: 700; margin-bottom: 0;}
.player-s {opacity: .75; margin-top: 0;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "moneyball_xgb.joblib")


@st.cache_data
def load_players():
    d = pd.read_csv(ROOT / "data" / "processed" / "app_players.csv")
    d["league_name"] = d["league"].map(LEAGUES)
    d["label"] = d["name"] + " (" + d["club_name"].fillna("?") + ")"
    return d


@st.cache_data
def load_history():
    h = pd.read_csv(ROOT / "data" / "processed" / "player_seasons.csv",
                    usecols=["player_id", "season", "market_value", "club_name", "minutes", "goals", "assists"])
    return h.dropna(subset=["market_value"])


def eur(x):
    return f"€{x / 1e6:,.1f}M" if x >= 1e6 else f"€{x / 1e3:,.0f}k"


def verdict(ratio):
    if ratio >= 1.5:
        return "UNDERVALUED", GREEN, "His performances are worth well above his market price."
    if ratio <= 1 / 1.5:
        return "OVERVALUED", RED, "His market price is well above what his performances justify."
    return "FAIR PRICE", GREY, "Market price and performance-based value agree (within ±50 %)."


def predict(rows):
    return 10 ** model.predict(pd.DataFrame(rows)[FEATURES])


def explain(X):
    """Exact XGBoost (TreeSHAP) contributions of each feature group, in log10 units (X: one-row DataFrame)."""
    pipe = model.model_
    Xt = pipe[:-1].transform(X)
    contrib = pipe[-1].get_booster().predict(xgb.DMatrix(np.asarray(Xt, dtype=float)), pred_contribs=True)[0]
    names = pipe[:-1].get_feature_names_out()
    per_feature = {}
    for n, c in zip(names, contrib[:-1]):
        raw = n.split("__", 1)[1]
        feat = next((f for f in CAT if raw.startswith(f + "_")), raw) if n.startswith("cat__") else raw
        per_feature[feat] = per_feature.get(feat, 0) + c
    # typical player of the season: model bias + market-inflation trend + residual effect of the season itself
    base = contrib[-1] + model.trend(X)[0] + per_feature.get("season", 0)
    groups = {g: sum(per_feature.get(f, 0) for f in fs) for g, fs in GROUPS.items()}
    return base, groups


def kpi(col, value, label):
    col.markdown(f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>',
                 unsafe_allow_html=True)


def card(col, label, value, extra=""):
    col.markdown(f'<div class="card"><div class="l">{label}</div><div class="v">{value}</div>{extra}</div>',
                 unsafe_allow_html=True)


model, players = load_model(), load_players()
metrics = json.load(open(ROOT / "models" / "metrics.json"))["test_season_2024_25"]

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### ⚽ Moneyball")
    st.markdown("ESILV A4 · Machine Learning project · group IF6  \n"
                "Gabriel Edmond · Ayyoub Benqasim · Hugo Dussart · Arthur Vanlaeres")
    st.divider()
    st.markdown("**How to read it**  \n"
                "🟢 **Undervalued** — model value ≥ 1.5 × market  \n"
                "⚪ **Fair price** — within ±50 %  \n"
                "🔴 **Overvalued** — model value ≤ market / 1.5")
    st.divider()
    st.markdown("**Model**: XGBoost trained on 2012/13 → 2024/25, performance features only (no price).  \n"
                "**Data**: Transfermarkt (Kaggle, CC0).")
    st.markdown("[Code on GitHub](https://github.com/GabEdm974/moneyball-if6)")

# ------------------------------------------------------------------ header
st.markdown("""<div class="hero"><h1>⚽ Moneyball — what is a player really worth?</h1>
<p>We price every player from <b>what he does on the pitch only</b> and compare it with his Transfermarkt market value,
like an analyst comparing a stock's intrinsic value with its price. Season 2025/26 · 14 European leagues.</p></div>""",
            unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
kpi(k1, f"{len(players):,}", "players valued (2025/26)")
kpi(k2, f"{metrics['R2 (log10)']:.3f}", "R² on an unseen season (2024/25)")
kpi(k3, f"{metrics['Median abs. % error']:.0f} %", "median error vs market")
kpi(k4, f"{metrics['Within ±50 %']:.0f} %", "players within ±50 % of market")
st.write("")

tab1, tab2, tab3, tab4 = st.tabs(["🔎 Value a player", "💰 Bargain finder", "🧪 Simulator", "📐 Method & limits"])

# ------------------------------------------------------------------ 1. value a player
with tab1:
    default = players.index[players["name"].eq("Kylian Mbappé")]
    choice = st.selectbox("Search a player", players["label"].sort_values(), index=None,
                          placeholder="Type a name, e.g. Mbappé, Yamal, Haaland…")
    p = players[players["label"] == choice].iloc[0] if choice else players.loc[default[0]] if len(default) else players.iloc[0]
    v, color, txt = verdict(p["ratio"])

    st.markdown(f'<p class="player-h">{p["name"]}</p><p class="player-s">{p["sub_position"]} · {p["age"]:.0f} y.o. · '
                f'{p["club_name"]} · {p["league_name"]} · {p["country_of_citizenship"]}</p>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    card(a, "Market value (Transfermarkt)", eur(p["market_value_now"]),
         f'<div class="l">published {p["latest_value_date"][:10]}</div>')
    diff = 100 * (p["ratio"] - 1)
    card(b, "Performance-based value (model)", eur(p["predicted_value"]),
         f'<div style="color:{GREEN if diff >= 0 else RED};font-weight:600">{diff:+.0f} % vs market</div>')
    card(c, "Verdict", f'<span class="badge" style="background:{color}">{v}</span>', f'<div class="l">{txt}</div>')
    st.write("")

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("**Why this value? — what the model adds or removes**")
        base, groups = explain(players.loc[[p.name], FEATURES])
        items = sorted(groups.items(), key=lambda kv: abs(kv[1]), reverse=True)
        labels = ["Typical player 2025/26"] + [g for g, _ in items] + ["This player"]
        fig = go.Figure(go.Waterfall(
            orientation="h", y=labels, x=[base] + [c for _, c in items] + [0],
            measure=["absolute"] + ["relative"] * len(items) + ["total"],
            text=[eur(10 ** base)] + [f"×{10 ** c:.2f}" for _, c in items] + [eur(p["predicted_value"])],
            textposition="outside", increasing=dict(marker_color=GREEN), decreasing=dict(marker_color=RED),
            totals=dict(marker_color=BLUE), connector=dict(line=dict(color="rgba(128,128,128,.4)"))))
        lo = min(np.cumsum([base] + [c for _, c in items]).min(), base) - .35
        hi = max(np.cumsum([base] + [c for _, c in items]).max(), base) + .45
        fig.update_layout(height=390, margin=dict(l=0, r=10, t=10, b=10), yaxis=dict(autorange="reversed"),
                          xaxis=dict(range=[lo, hi], title="log10(value)", showgrid=False), showlegend=False)
        st.plotly_chart(fig, width="stretch")
        st.caption("Exact XGBoost contributions (TreeSHAP), grouped. ×1.50 = this factor multiplies the value by 1.5. "
                   "Factors are rounded, so multiplying the labels can differ slightly from the final value.")
    with right:
        st.markdown("**Market value history (Transfermarkt)**")
        hist = load_history()
        hp = hist[hist["player_id"] == p["player_id"]].sort_values("season")
        hp = pd.concat([hp, pd.DataFrame([{"season": 2025, "market_value": p["market_value_now"]}])])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[f"{s}/{(s + 1) % 100:02d}" for s in hp["season"]], y=hp["market_value"] / 1e6,
                                 mode="lines+markers", name="Market value", line=dict(color=GREY, width=3)))
        fig.add_trace(go.Scatter(x=["2025/26"], y=[p["predicted_value"] / 1e6], mode="markers", name="Model 2025/26",
                                 marker=dict(color=color if color != GREY else BLUE, size=16, symbol="star")))
        fig.update_layout(height=250, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="€ million",
                          legend=dict(orientation="h", y=-.25))
        st.plotly_chart(fig, width="stretch")
        st.markdown(f"**Season 2025/26**\n\n"
                    f"- ⏱️ **{p['games']:.0f}** matches · **{p['minutes']:,.0f}** min (Europe {p['europe_minutes']:,.0f})\n"
                    f"- ⚽ **{p['goals']:.0f}** goals · **{p['assists']:.0f}** assists "
                    f"({p['goals_p90'] + p['assists_p90']:.2f} per 90 min)\n"
                    f"- 🏟️ Club league win rate **{100 * p['club_win_rate']:.0f} %**")

    st.markdown("**Players with a similar performance-based value (same position)**")
    peers = players[(players["position"] == p["position"]) & (players["player_id"] != p["player_id"])]
    peers = peers.iloc[(np.log(peers["predicted_value"]) - np.log(p["predicted_value"])).abs().argsort()[:6]]
    st.dataframe(
        peers.assign(model=peers["predicted_value"] / 1e6, market=peers["market_value_now"] / 1e6)
        [["name", "club_name", "league_name", "age", "model", "market", "ratio"]],
        column_config={"name": "Player", "club_name": "Club", "league_name": "League",
                       "age": st.column_config.NumberColumn("Age", format="%d"),
                       "model": st.column_config.NumberColumn("Model value", format="€%.1fM"),
                       "market": st.column_config.NumberColumn("Market value", format="€%.1fM"),
                       "ratio": st.column_config.NumberColumn("Model / market", format="×%.2f")},
        hide_index=True, width="stretch")

# ------------------------------------------------------------------ 2. bargain finder
with tab2:
    st.markdown("Find players whose **performances are worth more than their price**. "
                "Only players with at least 900 minutes this season.")
    f1, f2, f3, f4 = st.columns(4)
    leagues = f1.multiselect("Leagues", sorted(players["league_name"].unique()), placeholder="All leagues")
    positions = f2.multiselect("Positions", ["Goalkeeper", "Defender", "Midfield", "Attack"], placeholder="All")
    max_age = f3.slider("Max age", 17, 38, 26)
    budget = f4.slider("Budget (market value, M€)", 0.5, 100.0, (1.0, 30.0))
    q = players[(players["age"] <= max_age) & players["market_value_now"].between(budget[0] * 1e6, budget[1] * 1e6)
                & (players["minutes"] >= 900)]
    if leagues:
        q = q[q["league_name"].isin(leagues)]
    if positions:
        q = q[q["position"].isin(positions)]
    n_under = int((q["ratio"] >= 1.5).sum())
    m1, m2, m3 = st.columns(3)
    kpi(m1, f"{len(q):,}", "players match the filters")
    kpi(m2, f"{n_under:,}", "flagged undervalued (≥ ×1.5)")
    kpi(m3, f"×{q['ratio'].median():.2f}" if len(q) else "–", "median model / market")
    st.write("")
    top = q.nlargest(25, "ratio")
    st.dataframe(
        top.assign(model=top["predicted_value"] / 1e6, market=top["market_value_now"] / 1e6)
        [["name", "age", "position", "club_name", "league_name", "minutes", "goals", "assists",
          "market", "model", "ratio"]],
        column_config={"name": "Player", "club_name": "Club", "league_name": "League", "position": "Position",
                       "age": st.column_config.NumberColumn("Age", format="%d"),
                       "minutes": st.column_config.NumberColumn("Minutes", format="%d"),
                       "market": st.column_config.NumberColumn("Market value", format="€%.1fM"),
                       "model": st.column_config.NumberColumn("Model value", format="€%.1fM"),
                       "ratio": st.column_config.ProgressColumn("Model / market", format="×%.2f",
                                                                min_value=0.0, max_value=max(3.0, float(top["ratio"].max()) if len(top) else 3.0))},
        hide_index=True, width="stretch", height=420)
    if len(q):
        fig = px.scatter(q, x="market_value_now", y="predicted_value", color="position", hover_name="name",
                         hover_data={"club_name": True, "age": ":.0f", "market_value_now": False,
                                     "predicted_value": False, "position": False},
                         log_x=True, log_y=True, opacity=.65,
                         labels={"market_value_now": "Market value (€)", "predicted_value": "Model value (€)"})
        lo, hi = q[["market_value_now", "predicted_value"]].min().min(), q[["market_value_now", "predicted_value"]].max().max()
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="grey"))
        fig.add_shape(type="line", x0=lo, y0=lo * 1.5, x1=hi, y1=hi * 1.5, line=dict(dash="dot", color=GREEN))
        fig.update_layout(height=480, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Grey dashed line = model value equals market value. Above the green dotted line = undervalued (≥ ×1.5).")

# ------------------------------------------------------------------ 3. simulator
with tab3:
    st.markdown("Build a fictitious player and see **how the model prices him**. "
                "Inputs you do not set take the median of the position. Assumes the previous season looked the same.")
    i1, i2, i3 = st.columns(3)
    pos = i1.selectbox("Position", ["Attack", "Midfield", "Defender", "Goalkeeper"])
    base_pos = players[players["position"] == pos]
    sub = i1.selectbox("Sub-position", sorted(base_pos["sub_position"].dropna().unique()))
    league = i1.selectbox("League", list(LEAGUES), format_func=LEAGUES.get)
    age = i2.slider("Age", 17, 38, 23)
    minutes = i2.slider("Minutes played this season", 450, 5000, 2500, step=50)
    europe = i2.slider("…of which in European cups", 0, 1500, 0, step=30)
    goals = i3.slider("Goals", 0, 50, 8)
    assists = i3.slider("Assists", 0, 30, 5)
    win = i3.slider("Club league win rate (%)", 0, 100, 50) / 100

    def profile(lg=league, ag=age):
        row = base_pos[FEATURES].median(numeric_only=True).to_dict()
        league_min = minutes - europe
        row.update(dict(position=pos, sub_position=sub, foot="right", league=lg, age=ag, minutes=minutes,
                        league_minutes=league_min, europe_minutes=europe, league_full_games=league_min // 90,
                        games=max(minutes // 75, 1), goals=goals, assists=assists,
                        goals_p90=goals / (minutes / 90), assists_p90=assists / (minutes / 90),
                        prev_minutes=minutes, prev_league_minutes=league_min, prev_goals=goals,
                        prev_assists=assists, prev_games=max(minutes // 75, 1), club_win_rate=win,
                        club_goal_diff_pg=(win - .35) * 3, big5=int(lg in BIG5), plays_europe=int(europe > 0),
                        season=2025))
        return row

    value = predict([profile()])[0]
    st.write("")
    r1, r2 = st.columns([1, 2])
    card(r1, "Performance-based value", eur(value), f'<div class="l">{LEAGUES[league]} · {age} y.o.</div>')
    by_league = pd.DataFrame({"league": [LEAGUES[l] for l in LEAGUES],
                              "value": predict([profile(lg=l) for l in LEAGUES]) / 1e6,
                              "big5": ["Big-5" if l in BIG5 else "Other" for l in LEAGUES]}).sort_values("value")
    fig = px.bar(by_league, x="value", y="league", orientation="h", color="big5",
                 color_discrete_map={"Big-5": GREEN, "Other": GREY}, text=by_league["value"].map("€{:.1f}M".format),
                 labels={"value": "Model value (€ million)", "league": ""})
    fig.update_layout(height=430, margin=dict(t=30, l=0), legend_title_text="",
                      title=dict(text="Same player, different league", font=dict(size=15)))
    r2.plotly_chart(fig, width="stretch")
    ages = list(range(18, 37))
    by_age = pd.DataFrame({"age": ages, "value": predict([profile(ag=a) for a in ages]) / 1e6})
    fig = px.line(by_age, x="age", y="value", markers=True, labels={"value": "Model value (€ million)", "age": "Age"})
    fig.update_traces(line_color=BLUE)
    fig.add_vline(x=age, line_dash="dash", line_color=GREY)
    fig.update_layout(height=300, margin=dict(t=30), title=dict(text="Same player, different age", font=dict(size=15)))
    r1.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ 4. method
with tab4:
    m1, m2 = st.columns([1.2, 1])
    m1.markdown(f"""
#### How it works
1. **Data** — *Football Data from Transfermarkt* (Kaggle, CC0): 1.9 M appearances and 656 k valuations, aggregated into
   **65 k player-seasons** (14 European first divisions, 2012/13 → 2025/26).
2. **Target** — log10 of the market value published **just after** each season.
3. **Features** — performance only: minutes, goals, assists, European games, club strength, previous season, age,
   position, league. **No price information is ever used as an input.**
4. **Validation** — temporal split: train 2012/13–2022/23, tune on 2023/24, final test on **2024/25** (never seen).
5. **Model** — XGBoost on a *detrended* target: market inflation (×2.3 since 2012) is removed with a trend learned
   on the training seasons only, then added back.

#### Limits (honest)
- The model does not see injuries, contract length, youth potential, marketing value or hype.
- Back-test: once age is controlled for, "undervalued" players did **not** gain more market value the following
  year (p ≈ 0.69). This is a **price reference for scouting and negotiation**, not a trading signal.
- Transfermarkt values are expert estimates, not actual transfer fees.
""")
    with m2:
        st.markdown("#### Test season 2024/25")
        st.dataframe(pd.DataFrame({
            "Metric": ["R² (log10)", "Median absolute error", "Within ±50 % of market"],
            "Ridge baseline": ["0.832", "39 %", "49 %"],
            "XGBoost (final)": [f"{metrics['R2 (log10)']:.3f}", f"{metrics['Median abs. % error']:.0f} %",
                                f"{metrics['Within ±50 %']:.0f} %"]}), hide_index=True, width="stretch")
        imp = pd.DataFrame({"feature": ["Big-5 league", "Age", "Club goal difference", "League", "Minutes played",
                                        "Games", "Prev. season minutes", "Club win rate"],
                            "importance": [0.268, 0.215, 0.101, 0.086, 0.052, 0.024, 0.020, 0.019]})
        fig = px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h",
                     labels={"importance": "RMSE increase when shuffled", "feature": ""})
        fig.update_traces(marker_color=GREEN)
        fig.update_layout(height=320, margin=dict(t=30, l=0),
                          title=dict(text="What drives value (permutation importance)", font=dict(size=15)))
        st.plotly_chart(fig, width="stretch")
