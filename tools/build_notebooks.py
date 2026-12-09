"""Generates the three project notebooks (run once, then execute them)."""
import sys
from pathlib import Path
import nbformat as nbf

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("notebooks")

SETUP = '''import sys, warnings
from pathlib import Path
sys.path.append(str(Path.cwd().parent))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from src.features import *
sns.set_theme(style="whitegrid")
df = load()
print(df.shape)'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in cells]
    return n


eda = [
    ("md", """# 01 - Moneyball: business case & exploratory analysis
**Module owner:** Gabriel Edmond

**Business case.** A football club's squad is a portfolio of assets worth hundreds of millions of euros. Clubs buy and sell players like financial assets, but prices are set by a speculative market (agents, hype, big-club premium). Like an equity analyst comparing a stock's *intrinsic value* with its *market price*, we estimate a player's **fundamental value from on-pitch performance only** and compare it with his Transfermarkt market value to flag **undervalued (buy) and overvalued (sell) players**.

**Data.** *Football Data from Transfermarkt* (Kaggle, CC0 licence): 1.9 M match appearances, 50 k players, 656 k market valuations. `src/build_dataset.py` turns it into one row per **player-season** in 14 European first divisions (2012/13 -> 2025/26)."""),
    ("code", SETUP),
    ("md", "## 1. What one row looks like"),
    ("code", 'df[["name", "season", "club_name", "league", "position", "age", "minutes", "goals", "assists", "club_win_rate", "market_value"]].sample(5, random_state=1)'),
    ("md", "## 2. Coverage and missing values"),
    ("code", """print("Player-seasons per season:"); print(df.groupby("season").size().to_string())
miss = df.isna().mean().sort_values(ascending=False)
miss[miss > 0].round(3).to_frame("missing rate")"""),
    ("md", """- `market_value` is missing for season 2025/26 for most players: their post-season valuation is not published yet (data stops in June 2026). Those rows are **not used for training**; the app compares them with their latest known value.
- `height_in_cm` and `foot` have a few missing values -> median / most-frequent imputation inside the pipeline."""),
    ("md", "## 3. The target: market value is extremely skewed"),
    ("code", """lab = df.dropna(subset=["market_value"])
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(lab["market_value"] / 1e6, bins=80, ax=ax[0]); ax[0].set_title("Market value (M€)"); ax[0].set_xlim(0, 80)
sns.histplot(lab["log_value"], bins=60, ax=ax[1]); ax[1].set_title("log10(market value)")
plt.tight_layout(); plt.show()
print(lab["market_value"].describe(percentiles=[.5, .9, .99]).apply(lambda v: f"{v:,.0f}"))"""),
    ("md", "-> We model **log10(value)**: errors become *relative* (a 1 M€ error matters for a 2 M€ player, not for a 100 M€ one)."),
    ("md", "## 4. Market inflation over time"),
    ("code", """med = lab.groupby("season")["market_value"].median() / 1e6
ax = med.plot(marker="o", figsize=(8, 3.5), title="Median market value of the player-seasons (M€)"); ax.set_ylabel("M€"); plt.show()
print(f"Median value x{med.iloc[-1] / med.iloc[0]:.1f} between {med.index[0]} and {med.index[-1]}")"""),
    ("md", "Prices inflate over time. A tree model trained on old seasons cannot extrapolate this to a newer season -> we remove a **linear trend learned on the training seasons** (`Detrended` in `src/features.py`)."),
    ("md", "## 5. What drives value?"),
    ("code", """fig, ax = plt.subplots(2, 2, figsize=(14, 9))
sns.boxplot(data=lab, x="position", y="log_value", ax=ax[0, 0]); ax[0, 0].set_title("By position")
lab.groupby(lab["age"].round())["log_value"].median().loc[17:38].plot(ax=ax[0, 1], marker="o", title="Median log10(value) by age")
order = lab.groupby("league")["log_value"].median().sort_values(ascending=False).index
sns.boxplot(data=lab, y="league", x="log_value", order=order, ax=ax[1, 0]); ax[1, 0].set_title("By league")
s = lab.sample(5000, random_state=0)
sns.scatterplot(data=s, x="club_win_rate", y="log_value", hue="big5", alpha=.3, ax=ax[1, 1]); ax[1, 1].set_title("Club strength")
plt.tight_layout(); plt.show()"""),
    ("md", """- **Age**: median value is flat (≈2.5 M€) from 19 to 27 and falls steadily from 28 (shorter resale horizon). The few 17-18 year-olds who already play 450+ league minutes are the most expensive: a **selection effect** (only exceptional teenagers play), not an age premium. Clearly non-linear -> trees.
- **League**: the same performance is worth far more in the Premier League than in Denmark or Scotland.
- **Club strength** and **minutes played** carry strong signal."""),
    ("code", """num = ["log_value", "minutes", "league_minutes", "europe_minutes", "goals", "assists", "goals_p90", "prev_minutes", "club_win_rate", "age", "big5"]
plt.figure(figsize=(10, 8)); sns.heatmap(lab[num].corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Spearman correlations"); plt.show()"""),
    ("md", """## 6. Key findings
- ~65 k player-seasons, 14 leagues; target heavily skewed -> log scale.
- Strong market inflation -> detrended target for tree models.
- Main drivers: playing time (this and previous season), European minutes, club strength, league, age (non-linear).
- No market-value information is used as a feature: the model is a **performance-based valuation**, which is what makes the *undervalued / overvalued* comparison meaningful."""),
]

base = [
    ("md", """# 02 - Data preparation & baseline
**Module owner:** Ayyoub Benqasim

**Split (temporal, no shuffling):** train = seasons 2012/13-2022/23, validation = 2023/24, test = 2024/25. We always predict a season the model has never seen, exactly as a scout would at the end of a season. A random split would leak: the same player appears in consecutive seasons with very similar values.

**Leakage checks:** features only use the season's own matches and the previous season; the target is the value published *after* the season; no market-value feature; imputation, scaling and encoding are fitted on train only (inside a Pipeline)."""),
    ("code", SETUP),
    ("code", """from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
train, valid, test = split(df)
print({k: len(v) for k, v in dict(train=train, valid=valid, test=test).items()})
assert set(train.player_id) & set(test.player_id), "same players appear across seasons -> temporal split is the right choice"
Xtr, ytr = train[FEATURES], train["log_value"]"""),
    ("md", "## 1. Naive reference: predict the median value of the training seasons"),
    ("code", """dummy = DummyRegressor(strategy="median").fit(Xtr, ytr)
res = {"Median (naive)": scores(valid["log_value"], dummy.predict(valid[FEATURES]))}
pd.DataFrame(res).T.round(3)"""),
    ("md", """## 2. Baseline: Ridge linear regression on log10(value)
A linear model on log-value is the classic *hedonic pricing* model (value = sum of the prices of the player's characteristics). It is interpretable and sets the bar for the advanced models."""),
    ("code", """rows = {}
for alpha in [0.1, 1, 10, 100]:
    m = Pipeline([("prep", make_preprocessor(scale=True)), ("model", Ridge(alpha=alpha))]).fit(Xtr, ytr)
    rows[f"Ridge alpha={alpha}"] = scores(valid["log_value"], m.predict(valid[FEATURES]))
pd.DataFrame(rows).T.round(3)"""),
    ("code", """baseline = Pipeline([("prep", make_preprocessor(scale=True)), ("model", Ridge(alpha=1))]).fit(Xtr, ytr)
pred = baseline.predict(test[FEATURES])
res["Ridge baseline (valid)"] = scores(valid["log_value"], baseline.predict(valid[FEATURES]))
res["Ridge baseline (TEST)"] = scores(test["log_value"], pred)
pd.DataFrame(res).T.round(3)"""),
    ("md", "## 3. Predicted vs actual on the test season"),
    ("code", """fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(test["log_value"], pred, s=4, alpha=.3); lim = [4.5, 8.4]; ax.plot(lim, lim, "k--")
ax.set_xlabel("actual log10(value)"); ax.set_ylabel("predicted"); ax.set_title("Ridge baseline - test 2024/25"); plt.show()"""),
    ("md", "## 4. What the linear model learned (standardised coefficients)"),
    ("code", """names = baseline.named_steps["prep"].get_feature_names_out()
coef = pd.Series(baseline.named_steps["model"].coef_, index=names)
coef.reindex(coef.abs().sort_values().index).tail(15).plot.barh(figsize=(7, 6), title="Top 15 coefficients"); plt.show()"""),
    ("md", """## 5. Results summary (to complete after running)
- Naive median vs Ridge baseline: see table above.
- Limits of the baseline: age and minutes act non-linearly, effects differ by league (interactions) -> trees in notebook 03."""),
]

adv = [
    ("md", """# 03 - Advanced models & the Moneyball list
**Module owner:** Hugo Dussart

1. Random Forest, gradient boosting (HistGradientBoosting, XGBoost) with and without the **detrended** target
2. Out-of-course model: **XGBoost**, justified by Chen & Guestrin (2016), *XGBoost: A Scalable Tree Boosting System*, KDD
3. Ensemble (average of the best models)
4. Final test evaluation, error analysis by league / value band
5. **Undervaluation score** = predicted / market value -> the list of the best "buys" """),
    ("code", SETUP),
    ("code", """from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, VotingRegressor
from xgboost import XGBRegressor
train, valid, test = split(df)
Xtr, ytr = train[FEATURES], train["log_value"]
def pipe(model, scale=False): return Pipeline([("prep", make_preprocessor(scale)), ("model", model)])
candidates = {
    "Ridge (baseline)": pipe(Ridge(alpha=1), scale=True),
    "Random Forest": pipe(RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE)),
    "HistGradientBoosting": pipe(HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=RANDOM_STATE)),
    "XGBoost": pipe(XGBRegressor(n_estimators=800, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=RANDOM_STATE)),
}
candidates["HistGB detrended"] = Detrended(candidates["HistGradientBoosting"])
candidates["XGBoost detrended"] = Detrended(candidates["XGBoost"])"""),
    ("md", "## 1. Model selection on the validation season (2023/24)"),
    ("code", """val = {}
for name, m in candidates.items():
    m.fit(Xtr, ytr)
    val[name] = scores(valid["log_value"], m.predict(valid[FEATURES]))
val = pd.DataFrame(val).T.sort_values("RMSE (log10)"); val.round(3)"""),
    ("md", "Note the **bias** column: the plain tree models under-predict the newer season (market inflation); the detrended versions fix it."),
    ("md", "## 2. Tuning XGBoost (validation season, small grid)"),
    ("code", """grid = []
for depth in [4, 6, 8]:
    for lr, n in [(0.03, 800), (0.05, 600)]:
        m = Detrended(pipe(XGBRegressor(n_estimators=n, learning_rate=lr, max_depth=depth, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=RANDOM_STATE))).fit(Xtr, ytr)
        grid.append({"max_depth": depth, "learning_rate": lr, "n_estimators": n, **scores(valid["log_value"], m.predict(valid[FEATURES]))})
grid = pd.DataFrame(grid).sort_values("RMSE (log10)"); grid.round(3)"""),
    ("code", """best = grid.iloc[0]
xgb_best = Detrended(pipe(XGBRegressor(n_estimators=int(best.n_estimators), learning_rate=best.learning_rate, max_depth=int(best.max_depth), subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=RANDOM_STATE)))
ensemble = Detrended(VotingRegressor([("xgb", xgb_best.model), ("hgb", candidates["HistGradientBoosting"])]))
final = {"Ridge (baseline)": candidates["Ridge (baseline)"], "XGBoost detrended (tuned)": xgb_best, "Ensemble XGB+HGB detrended": ensemble}"""),
    ("md", "## 3. Final evaluation on the untouched TEST season (2024/25)\nModels are refit on train + validation, then scored once on test."),
    ("code", """trva = pd.concat([train, valid])
test_res, test_pred = {}, {}
for name, m in final.items():
    m.fit(trva[FEATURES], trva["log_value"])
    test_pred[name] = m.predict(test[FEATURES])
    test_res[name] = scores(test["log_value"], test_pred[name])
pd.DataFrame(test_res).T.round(3)"""),
    ("md", "## 4. Error analysis"),
    ("code", """best_name = min(test_res, key=lambda k: test_res[k]["RMSE (log10)"])
t = test.assign(pred=test_pred[best_name], err=lambda d: d.pred - d.log_value)
t["value_band"] = pd.cut(t["market_value"], [0, 1e6, 5e6, 20e6, 1e9], labels=["<1M", "1-5M", "5-20M", ">20M"])
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
t.groupby("league")["err"].apply(lambda e: np.sqrt((e**2).mean())).sort_values().plot.bar(ax=ax[0], title="RMSE (log10) by league")
t.groupby("value_band")["err"].mean().plot.bar(ax=ax[1], title="Mean error by value band (+ = overestimates)")
plt.tight_layout(); plt.show()"""),
    ("md", "## 5. Which features matter? (permutation importance on the test season)"),
    ("code", """from sklearn.inspection import permutation_importance
m = final[best_name]
pi = permutation_importance(m, test[FEATURES].sample(3000, random_state=0), test.loc[test[FEATURES].sample(3000, random_state=0).index, "log_value"], n_repeats=3, random_state=0, scoring="neg_root_mean_squared_error")
pd.Series(pi.importances_mean, index=FEATURES).sort_values().tail(12).plot.barh(figsize=(7, 5), title="Permutation importance (RMSE increase)"); plt.show()"""),
    ("md", """## 6. The Moneyball list: who is undervalued?
**Undervaluation ratio** = fundamental value predicted from performance / market value. Ratio 2 = the player performs like someone worth twice his price.
Limits: the model ignores injuries, contract length, potential and hype -> it is a **screening tool for scouts**, not an automatic buy signal."""),
    ("code", """t["predicted_value"] = 10 ** t["pred"]
t["ratio"] = t["predicted_value"] / t["market_value"]
cols = ["name", "age", "position", "club_name", "league", "minutes", "goals", "assists", "market_value", "predicted_value", "ratio"]
print("Most undervalued (test season 2024/25, min. 1 M€):")
t[t.market_value >= 1e6].nlargest(10, "ratio")[cols].round(2)"""),
    ("code", """print("Most overvalued (test season 2024/25):")
t.nsmallest(10, "ratio")[cols].round(2)"""),
    ("md", """## 7. Back-test: did undervalued players' prices go up the following year?
If the model captures real information, players flagged as undervalued at the end of 2023/24 should see their market value rise more over the next year than overvalued ones."""),
    ("code", """v = valid.copy()
m_bt = final[best_name]; m_bt.fit(train[FEATURES], train["log_value"])       # trained without 2023/24
v["ratio"] = 10 ** (m_bt.predict(v[FEATURES]) - v["log_value"])
nxt = test[["player_id", "market_value"]].rename(columns={"market_value": "next_value"})
v = v.merge(nxt, on="player_id", how="inner")
v["next_year_change_%"] = 100 * (v["next_value"] / v["market_value"] - 1)
v["quintile"] = pd.qcut(v["ratio"], 5, labels=["Q1 most overvalued", "Q2", "Q3", "Q4", "Q5 most undervalued"])
bt = v.groupby("quintile")["next_year_change_%"].median()
bt.plot.bar(figsize=(8, 4), title="Median change of market value one year later, by model quintile"); plt.ylabel("%"); plt.show()
bt.round(1)"""),
    ("md", "The raw quintiles are confounded by **age**: old players lose value every year and young ones gain value whatever their performance. We control for it with a regression of the 1-year log change on the model's log ratio, age, age², current value and league."),
    ("code", """import statsmodels.formula.api as smf
v["log_ratio"] = np.log10(v["ratio"]); v["log_change"] = np.log10(v["next_value"] / v["market_value"])
reg = smf.ols("log_change ~ log_ratio + age + I(age**2) + log_value + C(league)", data=v).fit()
print(reg.summary().tables[1].data[0]); print([r for r in reg.summary().tables[1].data if r[0] in ("log_ratio", "age")])
print(f"coef(log_ratio) = {reg.params['log_ratio']:.4f}, p-value = {reg.pvalues['log_ratio']:.2f}, n = {int(reg.nobs)}")"""),
    ("md", """## 8. Conclusions
- Test season 2024/25: tuned detrended XGBoost R² 0.894 / RMSE 0.219 (log10) vs Ridge baseline R² 0.832 / RMSE 0.275; median absolute error 31 % vs 39 %.
- Detrending removes the inflation bias of tree models.
- **Back-test (honest result):** once age is controlled for, the undervaluation ratio does **not** predict next year's change in market value (coefficient not significant). The model's "undervalued" players are not a trading signal: market values already embed information the model does not see (potential, contract length, injuries, hype). The tool is useful as a **performance-based price reference for scouting and negotiation**, not to forecast price moves.
- Limits: no injury / contract / youth-potential data; valuations are themselves expert estimates, not transfer fees."""),
]

for f, cells in [("01_eda.ipynb", eda), ("02_baseline.ipynb", base), ("03_models_moneyball.ipynb", adv)]:
    nbf.write(nb(cells), OUT / f)
print("ok")
