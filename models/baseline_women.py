"""Baseline women's models using only compact-result features (no box scores).

Self-contained: reads raw CSVs, engineers features, trains XGBoost + Ridge,
evaluates with leave-one-season-out CV.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# --- Hyperparameters ---
XGB_PARAMS = dict(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.6,
    random_state=42,
)
RIDGE_PARAMS = dict(alpha=1.0)
RF_PARAMS = dict(
    n_estimators=200,
    max_depth=5,
    min_samples_leaf=5,
    random_state=42,
)

SEASON_MIN = 2010


# ── Feature engineering ──────────────────────────────────────────────────────

def load_team_features():
    """Compute per-(Season, TeamID) features from compact results + seeds."""
    rs = pd.read_csv(DATA / "WRegularSeasonCompactResults.csv")
    rs = rs[rs["Season"] >= SEASON_MIN]

    # Winner perspective
    w = rs.assign(
        TeamID=rs["WTeamID"],
        win=1,
        margin=rs["WScore"] - rs["LScore"],
    )[["Season", "TeamID", "win", "margin"]]

    # Loser perspective
    l = rs.assign(
        TeamID=rs["LTeamID"],
        win=0,
        margin=rs["LScore"] - rs["WScore"],
    )[["Season", "TeamID", "win", "margin"]]

    games = pd.concat([w, l], ignore_index=True)

    win_rate = games.groupby(["Season", "TeamID"])["win"].mean().rename("win_rate")
    avg_win_margin = (
        games[games["win"] == 1]
        .groupby(["Season", "TeamID"])["margin"]
        .mean()
        .rename("avg_win_margin")
    )
    avg_loss_margin = (
        games[games["win"] == 0]
        .groupby(["Season", "TeamID"])["margin"]
        .mean()
        .rename("avg_loss_margin")
    )

    feats = pd.concat([win_rate, avg_win_margin, avg_loss_margin], axis=1).reset_index()
    # Teams with no wins/losses get NaN margins — fill with 0
    feats["avg_win_margin"] = feats["avg_win_margin"].fillna(0)
    feats["avg_loss_margin"] = feats["avg_loss_margin"].fillna(0)

    # Seeds
    seeds = pd.read_csv(DATA / "WNCAATourneySeeds.csv")
    seeds = seeds[seeds["Season"] >= SEASON_MIN]
    seeds["seed"] = seeds["Seed"].str[1:3].astype(int)
    seeds = seeds[["Season", "TeamID", "seed"]]

    feats = feats.merge(seeds, on=["Season", "TeamID"], how="inner")
    return feats


def build_matchups(feats):
    """Build doubled tournament matchup dataset."""
    tourney = pd.read_csv(DATA / "WNCAATourneyCompactResults.csv")
    tourney = tourney[tourney["Season"] >= SEASON_MIN]

    # Winner as T1
    g1 = tourney.assign(
        T1_TeamID=tourney["WTeamID"],
        T2_TeamID=tourney["LTeamID"],
        ScoreDiff=tourney["WScore"] - tourney["LScore"],
    )[["Season", "T1_TeamID", "T2_TeamID", "ScoreDiff"]]

    # Loser as T1
    g2 = tourney.assign(
        T1_TeamID=tourney["LTeamID"],
        T2_TeamID=tourney["WTeamID"],
        ScoreDiff=tourney["LScore"] - tourney["WScore"],
    )[["Season", "T1_TeamID", "T2_TeamID", "ScoreDiff"]]

    games = pd.concat([g1, g2], ignore_index=True)

    # Join features for T1 and T2
    t1 = feats.rename(columns={c: f"T1_{c}" for c in feats.columns if c not in ("Season", "TeamID")})
    t1 = t1.rename(columns={"TeamID": "T1_TeamID"})
    t2 = feats.rename(columns={c: f"T2_{c}" for c in feats.columns if c not in ("Season", "TeamID")})
    t2 = t2.rename(columns={"TeamID": "T2_TeamID"})

    games = games.merge(t1, on=["Season", "T1_TeamID"]).merge(t2, on=["Season", "T2_TeamID"])
    games["seed_diff"] = games["T1_seed"] - games["T2_seed"]
    return games


# ── Evaluation ───────────────────────────────────────────────────────────────

def evaluate(y_true, y_pred):
    mae = np.mean(np.abs(y_true - y_pred))
    mse = np.mean((y_true - y_pred) ** 2)
    acc = np.mean(np.sign(y_true) == np.sign(y_pred))
    return mae, mse, acc


def format_results(results_df):
    fmt = results_df.copy()
    for c in ["Train MAE", "Val MAE"]:
        fmt[c] = fmt[c].map("{:.2f}".format)
    for c in ["Train MSE", "Val MSE"]:
        fmt[c] = fmt[c].map("{:.1f}".format)
    for c in ["Train Acc", "Val Acc"]:
        fmt[c] = fmt[c].map("{:.1%}".format)
    return fmt


# ── XGBoost ──────────────────────────────────────────────────────────────────

XGB_FEATURES = [
    "T1_win_rate", "T1_avg_win_margin", "T1_avg_loss_margin", "T1_seed",
    "T2_win_rate", "T2_avg_win_margin", "T2_avg_loss_margin", "T2_seed",
    "seed_diff",
]


def run_xgb(df):
    logo = LeaveOneGroupOut()
    seasons = df["Season"].values
    X = df[XGB_FEATURES].values
    y = df["ScoreDiff"].values

    rows = []
    for train_idx, val_idx in logo.split(X, y, groups=seasons):
        season = seasons[val_idx[0]]
        model = XGBRegressor(**XGB_PARAMS)
        model.fit(X[train_idx], y[train_idx])
        t_mae, t_mse, t_acc = evaluate(y[train_idx], model.predict(X[train_idx]))
        v_mae, v_mse, v_acc = evaluate(y[val_idx], model.predict(X[val_idx]))
        rows.append({
            "Season": season,
            "Train MAE": t_mae, "Val MAE": v_mae,
            "Train MSE": t_mse, "Val MSE": v_mse,
            "Train Acc": t_acc, "Val Acc": v_acc,
        })

    results = pd.DataFrame(rows).sort_values("Season").reset_index(drop=True)

    # Final model for importances
    final = XGBRegressor(**XGB_PARAMS)
    final.fit(X, y)
    imps = sorted(zip(XGB_FEATURES, final.feature_importances_), key=lambda x: x[1], reverse=True)

    print(f"\n{'='*70}")
    print("  Women's Baseline XGBoost — ScoreDiff (compact results only)")
    print(f"{'='*70}")
    print("\nPer-season results:")
    print(format_results(results).to_string(index=False))
    means = results.drop(columns="Season").mean()
    print("\nCV averages:")
    print(f"  Train — MAE: {means['Train MAE']:.2f}  MSE: {means['Train MSE']:.1f}  Acc: {means['Train Acc']:.1%}")
    print(f"  Val   — MAE: {means['Val MAE']:.2f}  MSE: {means['Val MSE']:.1f}  Acc: {means['Val Acc']:.1%}")
    print("\nFeature importances (full model):")
    for feat, imp in imps:
        print(f"  {imp:6.4f}  {feat}")


# ── Ridge ────────────────────────────────────────────────────────────────────

RIDGE_NUMERIC = [
    "T1_win_rate", "T1_avg_win_margin", "T1_avg_loss_margin",
    "T2_win_rate", "T2_avg_win_margin", "T2_avg_loss_margin",
]
RIDGE_CATEGORICAL = ["T1_seed", "T2_seed"]
RIDGE_FEATURES = RIDGE_NUMERIC + RIDGE_CATEGORICAL


def build_ridge_pipeline():
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), RIDGE_NUMERIC),
        ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), RIDGE_CATEGORICAL),
    ], remainder="drop")
    return Pipeline([("pre", preprocessor), ("reg", Ridge(**RIDGE_PARAMS))])


def run_ridge(df):
    logo = LeaveOneGroupOut()
    seasons = df["Season"].values
    X = df[RIDGE_FEATURES]
    y = df["ScoreDiff"].values

    rows = []
    for train_idx, val_idx in logo.split(X, y, groups=seasons):
        season = seasons[val_idx[0]]
        pipe = build_ridge_pipeline()
        pipe.fit(X.iloc[train_idx], y[train_idx])
        t_mae, t_mse, t_acc = evaluate(y[train_idx], pipe.predict(X.iloc[train_idx]))
        v_mae, v_mse, v_acc = evaluate(y[val_idx], pipe.predict(X.iloc[val_idx]))
        rows.append({
            "Season": season,
            "Train MAE": t_mae, "Val MAE": v_mae,
            "Train MSE": t_mse, "Val MSE": v_mse,
            "Train Acc": t_acc, "Val Acc": v_acc,
        })

    results = pd.DataFrame(rows).sort_values("Season").reset_index(drop=True)

    # Final model for coefficients
    pipe = build_ridge_pipeline()
    pipe.fit(X, y)
    feat_names = list(RIDGE_NUMERIC) + list(
        pipe.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(RIDGE_CATEGORICAL)
    )
    coefs = pipe.named_steps["reg"].coef_
    ranked = sorted(zip(feat_names, coefs), key=lambda x: abs(x[1]), reverse=True)

    print(f"\n{'='*70}")
    print("  Women's Baseline Ridge — ScoreDiff (compact results only)")
    print(f"{'='*70}")
    print(f"\n  Ridge(alpha={RIDGE_PARAMS['alpha']})")
    print(f"  Categorical (one-hot): {RIDGE_CATEGORICAL}")
    print("\nPer-season results:")
    print(format_results(results).to_string(index=False))
    means = results.drop(columns="Season").mean()
    print("\nCV averages:")
    print(f"  Train — MAE: {means['Train MAE']:.2f}  MSE: {means['Train MSE']:.1f}  Acc: {means['Train Acc']:.1%}")
    print(f"  Val   — MAE: {means['Val MAE']:.2f}  MSE: {means['Val MSE']:.1f}  Acc: {means['Val Acc']:.1%}")
    print("\nTop 15 coefficients (full model, standardized):")
    for feat, coef in ranked[:15]:
        print(f"  {coef:+8.4f}  {feat}")


# ── Random Forest ────────────────────────────────────────────────────────────

def run_rf(df):
    logo = LeaveOneGroupOut()
    seasons = df["Season"].values
    X = df[XGB_FEATURES].values
    y = df["ScoreDiff"].values

    rows = []
    for train_idx, val_idx in logo.split(X, y, groups=seasons):
        season = seasons[val_idx[0]]
        model = RandomForestRegressor(**RF_PARAMS)
        model.fit(X[train_idx], y[train_idx])
        t_mae, t_mse, t_acc = evaluate(y[train_idx], model.predict(X[train_idx]))
        v_mae, v_mse, v_acc = evaluate(y[val_idx], model.predict(X[val_idx]))
        rows.append({
            "Season": season,
            "Train MAE": t_mae, "Val MAE": v_mae,
            "Train MSE": t_mse, "Val MSE": v_mse,
            "Train Acc": t_acc, "Val Acc": v_acc,
        })

    results = pd.DataFrame(rows).sort_values("Season").reset_index(drop=True)

    # Final model for importances
    final = RandomForestRegressor(**RF_PARAMS)
    final.fit(X, y)
    imps = sorted(zip(XGB_FEATURES, final.feature_importances_), key=lambda x: x[1], reverse=True)

    print(f"\n{'='*70}")
    print("  Women's Baseline Random Forest — ScoreDiff (compact results only)")
    print(f"{'='*70}")
    print(f"\n  {RF_PARAMS}")
    print("\nPer-season results:")
    print(format_results(results).to_string(index=False))
    means = results.drop(columns="Season").mean()
    print("\nCV averages:")
    print(f"  Train — MAE: {means['Train MAE']:.2f}  MSE: {means['Train MSE']:.1f}  Acc: {means['Train Acc']:.1%}")
    print(f"  Val   — MAE: {means['Val MAE']:.2f}  MSE: {means['Val MSE']:.1f}  Acc: {means['Val Acc']:.1%}")
    print("\nFeature importances (full model):")
    for feat, imp in imps:
        print(f"  {imp:6.4f}  {feat}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    feats = load_team_features()
    df = build_matchups(feats)
    print(f"Matchup dataset: {len(df)} rows, seasons {df['Season'].min()}–{df['Season'].max()}")
    run_xgb(df)
    run_ridge(df)
    run_rf(df)


if __name__ == "__main__":
    main()
