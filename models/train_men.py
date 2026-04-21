"""XGBoost training script for men's NCAA tournament ScoreDiff prediction.

Leave-one-season-out CV. Edit FEATURE_COLS and XGB_PARAMS to iterate.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import LeaveOneGroupOut
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "features"))
from constants import META_COLS

# --- Data source ---
USE_NORMALIZED = False  # set True to use z-score normalized features

# --- Feature sets (toggle by commenting/uncommenting) ---

# Default: all T1_*/T2_* feature columns (set dynamically below if None)
# FEATURE_COLS = None

# Alternative: seed + elo + quality only
FEATURE_COLS = [
    # "T1_seed",
    "T1_elo",
    "T1_quality",
    # "T2_seed",
    "T2_elo",
    "T2_quality",
    # "seed_diff",
    # "round"
]

# --- Hyperparameters ---
XGB_PARAMS = dict(
    n_estimators=350,
    max_depth=3,
    min_child_weight=2,
    learning_rate=0.01,
    subsample=0.8,
    random_state=42,
)


def evaluate(y_true, y_pred):
    """Return MAE, MSE, and sign-match accuracy."""
    mae = np.mean(np.abs(y_true - y_pred))
    mse = np.mean((y_true - y_pred) ** 2)
    acc = np.mean(np.sign(y_true) == np.sign(y_pred))
    return mae, mse, acc


def run_cv(df, features, label):
    """Leave-one-season-out CV. Returns per-season metrics DataFrame and
    permutation importances averaged across folds."""
    logo = LeaveOneGroupOut()
    seasons = df["Season"].values
    X = df[features].values
    y = df[label].values

    rows = []
    perm_imp_accum = np.zeros(len(features))
    n_folds = 0

    for train_idx, val_idx in logo.split(X, y, groups=seasons):
        season = seasons[val_idx[0]]
        model = XGBRegressor(**XGB_PARAMS)
        model.fit(X[train_idx], y[train_idx])

        train_pred = model.predict(X[train_idx])
        val_pred = model.predict(X[val_idx])

        t_mae, t_mse, t_acc = evaluate(y[train_idx], train_pred)
        v_mae, v_mse, v_acc = evaluate(y[val_idx], val_pred)

        # Permutation importance on validation fold
        perm = permutation_importance(
            model, X[val_idx], y[val_idx],
            n_repeats=10, random_state=42, scoring="neg_mean_squared_error",
        )
        perm_imp_accum += perm.importances_mean
        n_folds += 1

        rows.append(
            {
                "Season": season,
                "Train MAE": t_mae,
                "Val MAE": v_mae,
                "Train MSE": t_mse,
                "Val MSE": v_mse,
                "Train Acc": t_acc,
                "Val Acc": v_acc,
            }
        )

    perm_imp_avg = perm_imp_accum / n_folds
    perm_importances = sorted(
        zip(features, perm_imp_avg), key=lambda x: x[1], reverse=True,
    )

    return pd.DataFrame(rows).sort_values("Season").reset_index(drop=True), perm_importances


def print_results(results_df, importances, perm_importances):
    """Pretty-print CV results and feature importances."""
    print(f"\n{'='*70}")
    print("  Men's XGBoost — ScoreDiff")
    print(f"{'='*70}")

    print("\nPer-season results:")
    fmt = results_df.copy()
    for c in ["Train MAE", "Val MAE"]:
        fmt[c] = fmt[c].map("{:.2f}".format)
    for c in ["Train MSE", "Val MSE"]:
        fmt[c] = fmt[c].map("{:.1f}".format)
    for c in ["Train Acc", "Val Acc"]:
        fmt[c] = fmt[c].map("{:.1%}".format)
    print(fmt.to_string(index=False))

    print("\nCV averages:")
    means = results_df.drop(columns="Season").mean()
    print(
        f"  Train — MAE: {means['Train MAE']:.2f}  MSE: {means['Train MSE']:.1f}  Acc: {means['Train Acc']:.1%}"
    )
    print(
        f"  Val   — MAE: {means['Val MAE']:.2f}  MSE: {means['Val MSE']:.1f}  Acc: {means['Val Acc']:.1%}"
    )

    print("\nTop 15 feature importances — split count (full model):")
    for feat, imp in importances[:15]:
        print(f"  {imp:6.4f}  {feat}")

    print("\nTop 15 feature importances — permutation, neg MSE (CV avg):")
    for feat, imp in perm_importances[:15]:
        print(f"  {imp:+.4f}  {feat}")


def main():
    matchups_file = "matchups_normalized.csv" if USE_NORMALIZED else "matchups.csv"
    df = pd.read_csv(ROOT / "features" / matchups_file)
    df = df[df["men_women"] == 1].copy()

    global FEATURE_COLS
    if FEATURE_COLS is None:
        FEATURE_COLS = [c for c in df.columns if c not in META_COLS]

    # CV
    results, perm_imps = run_cv(df, FEATURE_COLS, "ScoreDiff")

    # Final model on all data
    final = XGBRegressor(**XGB_PARAMS)
    final.fit(df[FEATURE_COLS], df["ScoreDiff"])
    imps = sorted(
        zip(FEATURE_COLS, final.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )

    print_results(results, imps, perm_imps)


if __name__ == "__main__":
    main()
