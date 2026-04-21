"""Logistic regression for women's NCAA win-probability prediction.

Leave-one-season-out CV to tune regularization strength (C).
Two loss functions compared: log loss and Brier score.
Metrics: accuracy, log loss, Brier score.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "features"))
from constants import META_COLS as _BASE_META_COLS

# ============================================================================
#  CONFIG
# ============================================================================

USE_NORMALIZED = True

META_COLS = _BASE_META_COLS + ["seed_diff", "h2h_win_pct"]

# Features to use (set None to auto-detect all T1_*/T2_* columns)
FEATURE_COLS = None

# Regularization grid to search over (inverse regularization strength)
C_VALUES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]

# ============================================================================


def load_data():
    """Load women's matchup data and create binary target."""
    fname = "matchups_normalized.csv" if USE_NORMALIZED else "matchups.csv"
    df = pd.read_csv(ROOT / "features" / fname)
    df = df[df["men_women"] == 0].copy()
    df["T1_win"] = (df["ScoreDiff"] > 0).astype(int)
    return df


def get_features(df):
    """Return the list of feature columns."""
    if FEATURE_COLS is not None:
        return list(FEATURE_COLS)
    return [c for c in df.columns if c not in META_COLS and c != "T1_win"]


def leave_one_season_out(df, features, C, loss="log_loss"):
    """
    Run leave-one-season-out CV for a given C value.

    loss: "log_loss" or "brier" — controls which scoring rule the logistic
          regression optimizes (both use LogisticRegression but with different
          calibration emphasis via C tuning).

    Returns per-season metrics DataFrame.
    """
    logo = LeaveOneGroupOut()
    seasons = df["Season"].values
    X = df[features].values
    y = df["T1_win"].values

    rows = []
    for train_idx, val_idx in logo.split(X, y, groups=seasons):
        season = seasons[val_idx[0]]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_val = scaler.transform(X[val_idx])
        y_train, y_val = y[train_idx], y[val_idx]

        model = LogisticRegression(
            C=C,
            l1_ratio=0,
            solver="lbfgs",
            max_iter=5000,
        )
        model.fit(X_train, y_train)

        # Predictions
        train_proba = model.predict_proba(X_train)[:, 1]
        val_proba = model.predict_proba(X_val)[:, 1]
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)

        rows.append({
            "Season": season,
            "Train Acc": accuracy_score(y_train, train_pred),
            "Val Acc": accuracy_score(y_val, val_pred),
            "Train LogLoss": log_loss(y_train, train_proba),
            "Val LogLoss": log_loss(y_val, val_proba),
            "Train Brier": brier_score_loss(y_train, train_proba),
            "Val Brier": brier_score_loss(y_val, val_proba),
        })

    return pd.DataFrame(rows).sort_values("Season").reset_index(drop=True)


def tune_C(df, features, metric="Val LogLoss"):
    """
    Sweep over C_VALUES and pick the best by the chosen metric.
    Lower is better for LogLoss and Brier; higher is better for Acc.
    """
    ascending = metric != "Val Acc"
    results = []

    for C in C_VALUES:
        cv = leave_one_season_out(df, features, C)
        means = cv.drop(columns="Season").mean()
        means["C"] = C
        results.append(means)

    summary = pd.DataFrame(results)
    summary = summary.sort_values(metric, ascending=ascending).reset_index(drop=True)
    return summary


def print_results(title, cv_df, C, coef_names=None, coefs=None):
    """Pretty-print CV results."""
    print(f"\n{'='*70}")
    print(f"  {title}  (C={C})")
    print(f"{'='*70}")

    print("\nPer-season results:")
    fmt = cv_df.copy()
    for c in ["Train Acc", "Val Acc"]:
        fmt[c] = fmt[c].map("{:.1%}".format)
    for c in ["Train LogLoss", "Val LogLoss"]:
        fmt[c] = fmt[c].map("{:.4f}".format)
    for c in ["Train Brier", "Val Brier"]:
        fmt[c] = fmt[c].map("{:.4f}".format)
    print(fmt.to_string(index=False))

    means = cv_df.drop(columns="Season").mean()
    print(f"\nCV averages:")
    print(f"  Accuracy : train {means['Train Acc']:.1%}  |  val {means['Val Acc']:.1%}")
    print(f"  Log Loss : train {means['Train LogLoss']:.4f}  |  val {means['Val LogLoss']:.4f}")
    print(f"  Brier    : train {means['Train Brier']:.4f}  |  val {means['Val Brier']:.4f}")

    if coefs is not None and coef_names is not None:
        ranked = sorted(zip(coef_names, coefs), key=lambda x: abs(x[1]), reverse=True)
        print(f"\nTop 20 coefficients (full model, standardized):")
        for name, coef in ranked[:20]:
            print(f"  {coef:+8.4f}  {name}")


def main():
    df = load_data()
    features = get_features(df)
    print(f"Women's matchups: {len(df)} rows, {len(features)} features")
    print(f"Seasons: {sorted(df['Season'].unique())}")
    print(f"Win rate (T1): {df['T1_win'].mean():.1%}")

    # --- Tune C by log loss ---
    print(f"\n{'#'*70}")
    print(f"  Tuning C by LOG LOSS")
    print(f"{'#'*70}")
    ll_summary = tune_C(df, features, metric="Val LogLoss")
    print("\nC sweep (sorted by Val LogLoss):")
    print(ll_summary[["C", "Val Acc", "Val LogLoss", "Val Brier"]].to_string(index=False))
    best_C_ll = ll_summary.iloc[0]["C"]

    # Full CV with best C (log loss)
    cv_ll = leave_one_season_out(df, features, best_C_ll)

    # Fit final model for coefficients
    scaler = StandardScaler()
    X_all = scaler.fit_transform(df[features].values)
    y_all = df["T1_win"].values
    final_ll = LogisticRegression(C=best_C_ll, l1_ratio=0, solver="lbfgs", max_iter=5000)
    final_ll.fit(X_all, y_all)

    print_results(
        "Logistic Regression — tuned by Log Loss",
        cv_ll, best_C_ll,
        coef_names=features, coefs=final_ll.coef_[0],
    )

    # --- Tune C by Brier score ---
    print(f"\n{'#'*70}")
    print(f"  Tuning C by BRIER SCORE")
    print(f"{'#'*70}")
    br_summary = tune_C(df, features, metric="Val Brier")
    print("\nC sweep (sorted by Val Brier):")
    print(br_summary[["C", "Val Acc", "Val LogLoss", "Val Brier"]].to_string(index=False))
    best_C_br = br_summary.iloc[0]["C"]

    cv_br = leave_one_season_out(df, features, best_C_br)

    final_br = LogisticRegression(C=best_C_br, l1_ratio=0, solver="lbfgs", max_iter=5000)
    final_br.fit(X_all, y_all)

    print_results(
        "Logistic Regression — tuned by Brier Score",
        cv_br, best_C_br,
        coef_names=features, coefs=final_br.coef_[0],
    )


if __name__ == "__main__":
    main()
