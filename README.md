# ⚽ Moneyball – what is a football player really worth?

ESILV A4 Machine Learning project – group IF6 (Gabriel Edmond, Ayyoub Benqasim, Hugo Dussart, Arthur Vanlaeres)

**Live app:** https://moneyball-if6.streamlit.app · **Report:** [report/Report_Group_XX.pdf](report/Report_Group_XX.pdf)

A football squad is a portfolio of assets. Like an equity analyst comparing a stock's **intrinsic value** with its
**market price**, we estimate each player's **fundamental value from on-pitch performance only** and compare it with his
Transfermarkt market value to flag **undervalued** and **overvalued** players.

| Test season 2024/25 (never seen in training) | Ridge baseline | XGBoost (final) |
|---|---|---|
| R² on log10(value) | 0.832 | **0.894** |
| Median absolute error | 39 % | **31 %** |
| Predictions within ±50 % of market value | 49 % | **61 %** |

## Run the app
```bash
pip install -r requirements.txt
streamlit run app/app.py
```
The app works out of the box: the trained model (`models/`) and the scored players (`data/processed/app_players.csv`) are in the repository.

## Reproduce everything
1. Download *Football Data from Transfermarkt* (Kaggle, `davidcariboo/player-scores`, CC0 licence) and unzip the CSV files into `data/raw/`.
2. `python src/build_dataset.py` → `data/processed/player_seasons.csv` (one row per player-season, 65 k rows)
3. Run the notebooks in order:
   - `notebooks/01_eda.ipynb` – business case and exploratory analysis
   - `notebooks/02_baseline.ipynb` – temporal split, leakage checks, Ridge baseline
   - `notebooks/03_models_moneyball.ipynb` – Random Forest / gradient boosting / XGBoost, detrended target, error analysis, undervaluation list, back-test
4. `python src/train.py` → final model + scores for season 2025/26 used by the app

HTML versions of the executed notebooks are in `docs/`.

## Key methodological choices
- **Temporal split**: train 2012/13–2022/23, validation 2023/24, test 2024/25 (a random split would leak: the same player appears in consecutive seasons).
- **No price information as a feature**: the target is the value published after the season; features are performance, age, position, league, club strength.
- **Detrended target**: market inflation (median value ×2.3 since 2012) is removed with a trend learned on training seasons, otherwise tree models under-predict new seasons.
- **Honest back-test**: once age is controlled for, "undervalued" players did not gain more market value the following year (p ≈ 0.69) → the tool is a price reference for scouting and negotiation, not a trading signal.

## Repository
```
app/app.py                 Streamlit application
src/build_dataset.py       raw Transfermarkt CSVs -> player-season table
src/features.py            features, temporal split, preprocessing, Detrended wrapper, metrics
src/train.py               final model + app scores
notebooks/                 01 EDA, 02 baseline, 03 advanced models
models/                    trained model + test metrics
data/processed/            player-season table and app scores (CC0 data)
docs/                      executed notebooks in HTML
ai_governance/             CONTRIBUTIONS, PROMPT_LOG, AI_AUDIT
```
