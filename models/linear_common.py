"""Shared functions for linear model training and evaluation.

Parameterized versions of the logic in linear_men.py / linear_women.py,
designed to be called in a loop by tune_linear.py.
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

META_COLS = _BASE_META_COLS + ["seed_diff"]

_REG_CONSTRUCTORS = {
    "ridge": Ridge,
    "lasso": Lasso,
    "elasticnet": ElasticNet,
}


def build_pipeline(numeric_cols, categorical_cols, reg_type, reg_params):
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
    model = _REG_CONSTRUCTORS[reg_type](**reg_params)
    return Pipeline([("pre", preprocessor), ("reg", model)])


def evaluate(y_true, y_pred):
    """Return dict with mae, mse, sign_accuracy."""
    return {
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "mse": float(np.mean((y_true - y_pred) ** 2)),
        "acc": float(np.mean(np.sign(y_true) == np.sign(y_pred))),
    }


def get_feature_names(pipe, numeric_cols, categorical_cols):
    """Extract feature names from the fitted pipeline."""
    names = list(numeric_cols)
    if categorical_cols:
        cat_transformer = pipe.named_steps["pre"].named_transformers_["cat"]
        names += list(cat_transformer.get_feature_names_out(categorical_cols))
    return names


def run_cv(df, features, categorical_cols, reg_type, reg_params):
    """Leave-one-season-out CV.

    Returns (per_season_df, means_dict) where means_dict has keys:
        val_mae, val_mse, val_acc, train_mae, train_mse, train_acc
    """
    numeric_cols = [c for c in features if c not in categorical_cols]
    logo = LeaveOneGroupOut()
    seasons = df["Season"].values
    X = df[features]
    y = df["ScoreDiff"].values

    rows = []
    for train_idx, val_idx in logo.split(X, y, groups=seasons):
        season = seasons[val_idx[0]]
        pipe = build_pipeline(numeric_cols, categorical_cols, reg_type, reg_params)
        pipe.fit(X.iloc[train_idx], y[train_idx])

        train_metrics = evaluate(y[train_idx], pipe.predict(X.iloc[train_idx]))
        val_metrics = evaluate(y[val_idx], pipe.predict(X.iloc[val_idx]))

        rows.append({
            "Season": season,
            "Train MAE": train_metrics["mae"], "Val MAE": val_metrics["mae"],
            "Train MSE": train_metrics["mse"], "Val MSE": val_metrics["mse"],
            "Train Acc": train_metrics["acc"], "Val Acc": val_metrics["acc"],
        })

    per_season = pd.DataFrame(rows).sort_values("Season").reset_index(drop=True)
    means = per_season.drop(columns="Season").mean()
    means_dict = {
        "val_mae": means["Val MAE"],
        "val_mse": means["Val MSE"],
        "val_acc": means["Val Acc"],
        "train_mae": means["Train MAE"],
        "train_mse": means["Train MSE"],
        "train_acc": means["Train Acc"],
    }
    return per_season, means_dict
