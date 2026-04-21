# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

NCAA March ML Mania Kaggle competition — predict NCAA tournament game outcomes for both men's and women's brackets. The target is win probability for a given matchup.

## Environment & Commands

This project uses `uv` for package management (Python 3.14).

```bash
# Install dependencies
uv sync

# Run feature engineering (regenerates features/team_features.csv)
uv run python features/engineer.py

# Launch Jupyter for notebook exploration
uv run jupyter notebook notebooks/
```

## Architecture

### Data flow

```
data/*.csv  →  features/engineer.py  →  features/team_features.csv  →  model training
```

Raw Kaggle CSVs live in `data/`. The feature pipeline is self-contained in `features/engineer.py` and outputs one row per `(Season, TeamID)` to `features/team_features.csv`.

### Feature engineering (`features/engineer.py`)

Five features are computed per team per season:

1. **Seed** — tournament seed number extracted from the seed string (e.g. `"W01"` → `1`)
2. **Box-score averages** — mean regular-season stats (own and opponent) normalized to a 40-minute baseline to make overtime games comparable to regulation. Each game is viewed from both the winner and loser perspective (own stats vs opponent stats) then averaged per team.
3. **Win/loss margins** — average point differential in wins and losses separately
4. **Elo** — end-of-regular-season Elo rating; resets to 1000 each season, K=100, width=400. Games processed in DayNum order.
5. **GLM quality** — team strength coefficient from `PointDiff ~ -1 + T1_TeamID + T2_TeamID` (one row per game, WTeamID→T1, LTeamID→T2); only tournament teams and teams that beat a tournament team are modeled explicitly (others collapsed to dummy `"0000"`)

The pipeline works directly with the raw W/L columns — no data doubling. Box-score averages build two views per game (winner perspective + loser perspective) and concat them for groupby, but this is a reshape, not duplication of information.

Coverage: men's detailed results from 2003, women's from 2010. The `men_women` flag (1=men, 0=women) is derived from TeamID prefix (`1xxx` = men, `3xxx` = women).

### Matchup model convention

`features/FEATURES.md` documents all columns. When building a matchup model, `team_features.csv` is joined twice — once for each team — and prefixed `T1_` / `T2_`. The label is `T1` wins (binary).

### Notebooks

- `notebooks/men_notebook.ipynb` — primary development notebook
- `notebooks/Vilnius NCAA.ipynb` — reference approach this project follows
- `notebooks/gold-medal-solution-mike-kim.ipynb` — gold-medal reference solution
