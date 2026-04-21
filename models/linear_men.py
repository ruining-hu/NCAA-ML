"""Linear regression (with regularization) for men's NCAA ScoreDiff prediction.

Trains on extended matchups (NCAA + secondary tournaments: NIT, CBI, etc.)
but validates only on NCAA tournament results in leave-one-season-out CV.

Edit the CONFIG section to iterate on:
  - Feature sets
  - Regularization type and strength
  - Categorical encoding for discrete features (e.g. seed)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "features"))
from constants import META_COLS as _BASE_META_COLS

# ============================================================================
#  CONFIG — edit this section to iterate
# ============================================================================

# --- Data source ---
USE_NORMALIZED = False  # set True to use z-score normalized features
USE_EXTENDED = True    # set True to train on NCAA + secondary tourneys (validate on NCAA only)

META_COLS = _BASE_META_COLS + ["seed_diff"]

# --- Feature sets (toggle by commenting/uncommenting) ---

# Default: all T1_*/T2_* feature columns (set dynamically if None)
FEATURE_COLS = [
    # "T1_seed",
    "T1_elo",
    "T1_quality",
    # "T2_seed",
    "T2_elo",
    "T2_quality",
    # "T1_mm_exp5",
    # "T2_mm_exp5",
    # "seed_diff",
    # "round",
    # "T1_conf_quality",
    # "T2_conf_quality",
    # "T1_enc_style_0",
    # "T1_enc_style_1",
    # "T1_enc_style_2",
    # "T1_enc_style_3",
    # "T1_enc_style_4",
    # "T1_enc_style_5",
    # "T1_enc_style_6",
    # "T1_enc_style_7",
    # "T2_enc_style_0",
    # "T2_enc_style_1",
    # "T2_enc_style_2",
    # "T2_enc_style_3",
    # "T2_enc_style_4",
    # "T2_enc_style_5",
    # "T2_enc_style_6",
    # "T2_enc_style_7",
    # "T1_enc_ability",
    # "T2_enc_ability"
]

# Alternative: seed + elo + quality only
# FEATURE_COLS = [
#     "T1_seed", "T1_elo", "T1_quality",
#     "T2_seed", "T2_elo", "T2_quality",
#     "seed_diff",
# ]

# --- Categorical encoding ---
# Columns listed here get one-hot encoded instead of scaled numerically.
# Set to [] to treat everything as numeric.
CATEGORICAL_COLS = ["T1_seed", "T2_seed"]
# CATEGORICAL_COLS = []  # treat seeds as numeric

# --- Regularization ---
# Options: "ridge", "lasso", "elasticnet"
REGULARIZATION = "ridge"

# Params per regularization type (only the active one matters)
RIDGE_PARAMS = dict(alpha=0.0)
LASSO_PARAMS = dict(alpha=0.1, max_iter=10000)
ELASTICNET_PARAMS = dict(alpha=0.1, l1_ratio=0.5, max_iter=10000)

# ============================================================================
#  END CONFIG
# ============================================================================

MODELS = {
    "ridge": lambda: Ridge(**RIDGE_PARAMS),
    "lasso": lambda: Lasso(**LASSO_PARAMS),
    "elasticnet": lambda: ElasticNet(**ELASTICNET_PARAMS),
}


def build_pipeline(numeric_cols, categorical_cols):
    """Build a sklearn pipeline with preprocessing + linear model."""
    transformers = []
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))
    if categorical_cols:
        transformers.append((
            "cat",
            OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
            categorical_cols,
        ))

    preprocessor = ColumnTransformer(transformers, remainder="drop")
    model = MODELS[REGULARIZATION]()
    return Pipeline([("pre", preprocessor), ("reg", model)])


def evaluate(y_true, y_pred):
    """Return MAE, MSE, and sign-match accuracy."""
    mae = np.mean(np.abs(y_true - y_pred))
    mse = np.mean((y_true - y_pred) ** 2)
    acc = np.mean(np.sign(y_true) == np.sign(y_pred))
    return mae, mse, acc


def run_cv(df, features, categorical_cols):
    """Leave-one-season-out CV. Returns per-season metrics DataFrame.

    Training uses all rows (NCAA + secondary tourneys when USE_EXTENDED=True).
    Validation is restricted to NCAA tournament rows only.
    """
    numeric_cols = [c for c in features if c not in categorical_cols]
    logo = LeaveOneGroupOut()
    seasons = df["Season"].values
    X = df[features]
    y = df["ScoreDiff"].values
    is_ncaa = (df["source"] == "ncaa").values if "source" in df.columns else np.ones(len(df), dtype=bool)

    rows = []
    for train_idx, val_idx in logo.split(X, y, groups=seasons):
        season = seasons[val_idx[0]]

        # Train on all data from other seasons
        pipe = build_pipeline(numeric_cols, categorical_cols)
        pipe.fit(X.iloc[train_idx], y[train_idx])

        # Validate only on NCAA tournament games
        ncaa_val_idx = val_idx[is_ncaa[val_idx]]
        if len(ncaa_val_idx) == 0:
            continue

        train_pred = pipe.predict(X.iloc[train_idx])
        val_pred = pipe.predict(X.iloc[ncaa_val_idx])

        t_mae, t_mse, t_acc = evaluate(y[train_idx], train_pred)
        v_mae, v_mse, v_acc = evaluate(y[ncaa_val_idx], val_pred)

        rows.append({
            "Season": season,
            "Train MAE": t_mae, "Val MAE": v_mae,
            "Train MSE": t_mse, "Val MSE": v_mse,
            "Train Acc": t_acc, "Val Acc": v_acc,
        })

    return pd.DataFrame(rows).sort_values("Season").reset_index(drop=True)


def get_feature_names(pipe, numeric_cols, categorical_cols):
    """Extract feature names from the fitted pipeline."""
    names = list(numeric_cols)
    if categorical_cols:
        cat_transformer = pipe.named_steps["pre"].named_transformers_["cat"]
        names += list(cat_transformer.get_feature_names_out(categorical_cols))
    return names


def print_results(results_df, pipe, numeric_cols, categorical_cols):
    """Pretty-print CV results, config, and coefficients."""
    print(f"\n{'='*70}")
    data_label = "extended" if USE_EXTENDED else "NCAA-only"
    print(f"  Men's Linear ({REGULARIZATION}) — ScoreDiff — {data_label}")
    print(f"{'='*70}")

    # Print active config
    params = {"ridge": RIDGE_PARAMS, "lasso": LASSO_PARAMS, "elasticnet": ELASTICNET_PARAMS}[REGULARIZATION]
    print(f"\n  Regularization: {REGULARIZATION}  {params}")
    print(f"  Categorical (one-hot): {categorical_cols or 'none'}")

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
    print(f"  Train — MAE: {means['Train MAE']:.2f}  MSE: {means['Train MSE']:.1f}  Acc: {means['Train Acc']:.1%}")
    print(f"  Val   — MAE: {means['Val MAE']:.2f}  MSE: {means['Val MSE']:.1f}  Acc: {means['Val Acc']:.1%}")

    # Coefficients from full model
    feat_names = get_feature_names(pipe, numeric_cols, categorical_cols)
    coefs = pipe.named_steps["reg"].coef_
    ranked = sorted(zip(feat_names, coefs), key=lambda x: abs(x[1]), reverse=True)

    print("\nTop 15 coefficients (full model, standardized):")
    for feat, coef in ranked[:15]:
        print(f"  {coef:+8.4f}  {feat}")


def main():
    if USE_EXTENDED:
        matchups_file = "matchups_extended_normalized.csv" if USE_NORMALIZED else "matchups_extended.csv"
    else:
        matchups_file = "matchups_normalized.csv" if USE_NORMALIZED else "matchups.csv"
    df = pd.read_csv(ROOT / "features" / matchups_file, low_memory=False)
    df = df[df["men_women"] == 1].copy()

    global FEATURE_COLS
    if FEATURE_COLS is None:
        FEATURE_COLS = [c for c in df.columns if c not in META_COLS]

    categorical_cols = [c for c in CATEGORICAL_COLS if c in FEATURE_COLS]
    numeric_cols = [c for c in FEATURE_COLS if c not in categorical_cols]

    # CV
    results = run_cv(df, FEATURE_COLS, categorical_cols)

    # Final model on all data
    pipe = build_pipeline(numeric_cols, categorical_cols)
    pipe.fit(df[FEATURE_COLS], df["ScoreDiff"])

    print_results(results, pipe, numeric_cols, categorical_cols)


if __name__ == "__main__":
    main()
