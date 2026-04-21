"""Grid search over linear model configs with JSONL experiment logging.

Usage:
    uv run python models/tune_linear.py                     # full grid, both genders
    uv run python models/tune_linear.py --gender men        # men only
    uv run python models/tune_linear.py --gender combined   # men+women together
    uv run python models/tune_linear.py --compare           # print leaderboard
    uv run python models/tune_linear.py --compare --sort val_mae --top 30
    uv run python models/tune_linear.py --detail 5          # coefficients for run #5
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from linear_common import META_COLS, ROOT, build_pipeline, evaluate, get_feature_names, run_cv

LOG_PATH = Path(__file__).resolve().parent / "experiments.jsonl"

# ---------------------------------------------------------------------------
#  Feature groups — base names (auto-expanded to T1_/T2_ prefixes)
# ---------------------------------------------------------------------------

OWN_BOX = [
    "avg_score", "avg_fgm", "avg_fga", "avg_fg3m", "avg_fg3a",
    "avg_ftm", "avg_fta", "avg_oreb", "avg_dreb", "avg_ast",
    "avg_tov", "avg_stl", "avg_blk", "avg_pf",
]

OPP_BOX = [f"avg_opp_{s.split('_', 1)[1]}" for s in OWN_BOX]

OPP_CHANGE = [f"{s}_change" for s in OPP_BOX]

FEATURE_GROUPS = {
    "all": None,  # sentinel — means use every non-meta column
    "core": ["seed", "elo", "quality"],
    "core_margin": ["seed", "elo", "quality", "avg_margin"],
    "signals": [
        "seed", "elo", "quality", "avg_margin",
        "avg_win_margin", "avg_lose_margin", "win_ratio_14d", "sos_win_rate",
    ],
    "box_only": ["seed"] + OWN_BOX,
    "box_and_opp": ["seed"] + OWN_BOX + OPP_BOX,
}


def expand_features(base_names, all_columns, combined=False):
    """Expand base feature names to T1_/T2_ prefixed columns.

    If base_names is None, returns all non-meta columns (the 'all' group).
    Also includes seed_diff and h2h_win_pct when present.
    When combined=True, adds men_women to every feature group.
    """
    if base_names is None:
        exclude = META_COLS if not combined else [c for c in META_COLS if c != "men_women"]
        return [c for c in all_columns if c not in exclude]

    cols = []
    for name in base_names:
        for prefix in ("T1_", "T2_"):
            col = f"{prefix}{name}"
            if col in all_columns:
                cols.append(col)
    # Always include seed_diff and h2h_win_pct if they exist
    for extra in ("seed_diff", "h2h_win_pct"):
        if extra in all_columns and extra not in cols:
            cols.append(extra)
    if combined and "men_women" in all_columns and "men_women" not in cols:
        cols.append("men_women")
    return cols


# ---------------------------------------------------------------------------
#  Regularization grid
# ---------------------------------------------------------------------------

def build_reg_grid():
    """Return list of (reg_type, reg_params) tuples."""
    grid = []

    for alpha in [1, 10, 50, 100, 300, 500, 800, 1500]:
        grid.append(("ridge", {"alpha": alpha}))

    for alpha in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]:
        grid.append(("lasso", {"alpha": alpha, "max_iter": 10_000}))

    for alpha in [0.01, 0.05, 0.1, 0.5, 1.0]:
        for l1 in [0.2, 0.5, 0.8]:
            grid.append(("elasticnet", {"alpha": alpha, "l1_ratio": l1, "max_iter": 10_000}))

    return grid


# ---------------------------------------------------------------------------
#  Logging
# ---------------------------------------------------------------------------

def log_run(entry):
    """Append one JSON object to experiments.jsonl."""
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")


def load_log():
    """Load experiments.jsonl into a DataFrame."""
    if not LOG_PATH.exists():
        print("No experiments.jsonl found. Run a sweep first.")
        sys.exit(1)
    return pd.read_json(LOG_PATH, lines=True)


# ---------------------------------------------------------------------------
#  Sweep
# ---------------------------------------------------------------------------

def run_sweep(genders, normalized_options=(True, False), categorical_options=(True, False)):
    """Run the full grid sweep."""
    reg_grid = build_reg_grid()
    total_configs = (
        len(reg_grid) * len(FEATURE_GROUPS)
        * len(categorical_options) * len(normalized_options) * len(genders)
    )
    print(f"Sweeping {total_configs} configurations...")

    count = 0
    for normalized in normalized_options:
        matchups_file = "matchups_normalized.csv" if normalized else "matchups.csv"
        df_all = pd.read_csv(ROOT / "features" / matchups_file)

        for gender in genders:
            if gender == "combined":
                df = df_all.copy()
            else:
                gender_flag = 1 if gender == "men" else 0
                df = df_all[df_all["men_women"] == gender_flag].copy()
            all_columns = list(df.columns)

            is_combined = gender == "combined"
            for group_name, base_names in FEATURE_GROUPS.items():
                features = expand_features(base_names, all_columns, combined=is_combined)
                if not features:
                    continue

                for use_cat in categorical_options:
                    cat_cols = (
                        [c for c in ["T1_seed", "T2_seed"] if c in features]
                        if use_cat else []
                    )

                    for reg_type, reg_params in reg_grid:
                        count += 1
                        label = f"[{count}/{total_configs}]"
                        print(
                            f"  {label} {gender} | {group_name} | "
                            f"{'norm' if normalized else 'raw'} | "
                            f"cat={'yes' if use_cat else 'no'} | "
                            f"{reg_type} {reg_params}",
                            end="",
                        )

                        try:
                            _, means = run_cv(df, features, cat_cols, reg_type, reg_params)

                            # Fit final model on all data for coefficients
                            numeric_cols = [c for c in features if c not in cat_cols]
                            pipe = build_pipeline(numeric_cols, cat_cols, reg_type, reg_params)
                            pipe.fit(df[features], df["ScoreDiff"])

                            feat_names = get_feature_names(pipe, numeric_cols, cat_cols)
                            coefs = pipe.named_steps["reg"].coef_
                            coef_dict = {
                                name: round(float(c), 6)
                                for name, c in zip(feat_names, coefs)
                            }

                            entry = {
                                "timestamp": datetime.now(timezone.utc).isoformat(),
                                "gender": gender,
                                "normalized": normalized,
                                "feature_group": group_name,
                                "n_features": len(features),
                                "categorical": use_cat,
                                "reg_type": reg_type,
                                "reg_params": reg_params,
                                **means,
                                "coefficients": coef_dict,
                            }
                            log_run(entry)
                            print(f"  -> val_mae={means['val_mae']:.3f}")

                        except Exception as e:
                            print(f"  -> ERROR: {e}")

    print(f"\nDone. {count} configs logged to {LOG_PATH}")


# ---------------------------------------------------------------------------
#  Comparison / detail views
# ---------------------------------------------------------------------------

def print_leaderboard(sort_by="val_mae", top=20, gender_filter=None):
    """Print sorted leaderboard from the log."""
    df = load_log()
    if gender_filter:
        df = df[df["gender"] == gender_filter]

    ascending = sort_by != "val_acc"
    df = df.sort_values(sort_by, ascending=ascending).reset_index(drop=True)
    df.index.name = "rank"

    display_cols = [
        "gender", "normalized", "feature_group", "n_features", "categorical",
        "reg_type", "reg_params",
        "val_mae", "val_mse", "val_acc",
        "train_mae", "train_mse", "train_acc",
    ]
    display_cols = [c for c in display_cols if c in df.columns]

    fmt = df[display_cols].head(top).copy()
    for c in ["val_mae", "train_mae"]:
        if c in fmt.columns:
            fmt[c] = fmt[c].map("{:.4f}".format)
    for c in ["val_mse", "train_mse"]:
        if c in fmt.columns:
            fmt[c] = fmt[c].map("{:.2f}".format)
    for c in ["val_acc", "train_acc"]:
        if c in fmt.columns:
            fmt[c] = fmt[c].map("{:.2%}".format)

    print(f"\nLeaderboard (sorted by {sort_by}, top {top}):\n")
    print(fmt.to_string())
    print(f"\nTotal experiments: {len(df)}")


def print_detail(run_idx):
    """Print full details including coefficients for a specific run."""
    df = load_log()
    if run_idx < 0 or run_idx >= len(df):
        print(f"Run index {run_idx} out of range (0-{len(df)-1})")
        sys.exit(1)

    row = df.iloc[run_idx]
    print(f"\n{'='*60}")
    print(f"  Run #{run_idx}")
    print(f"{'='*60}")

    for key in ["timestamp", "gender", "normalized", "feature_group",
                 "n_features", "categorical", "reg_type", "reg_params"]:
        print(f"  {key}: {row[key]}")

    print(f"\n  Validation:  MAE={row['val_mae']:.4f}  MSE={row['val_mse']:.2f}  Acc={row['val_acc']:.2%}")
    print(f"  Training:    MAE={row['train_mae']:.4f}  MSE={row['train_mse']:.2f}  Acc={row['train_acc']:.2%}")

    coefs = row.get("coefficients", {})
    if isinstance(coefs, str):
        coefs = json.loads(coefs)
    if coefs:
        ranked = sorted(coefs.items(), key=lambda x: abs(x[1]), reverse=True)
        print(f"\n  Coefficients ({len(ranked)} features):")
        for name, val in ranked:
            print(f"    {val:+10.6f}  {name}")


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Linear model hyperparameter sweep")
    parser.add_argument("--gender", choices=["men", "women", "combined"], help="Run only one gender (or 'combined' for both together)")
    parser.add_argument("--compare", action="store_true", help="Print leaderboard from log")
    parser.add_argument("--sort", default="val_mae", help="Sort column for --compare")
    parser.add_argument("--top", type=int, default=20, help="Number of rows for --compare")
    parser.add_argument("--detail", type=int, metavar="N", help="Show full detail for run #N")
    args = parser.parse_args()

    if args.detail is not None:
        print_detail(args.detail)
        return

    if args.compare:
        print_leaderboard(sort_by=args.sort, top=args.top, gender_filter=args.gender)
        return

    if args.gender:
        genders = [args.gender]
    else:
        genders = ["men", "women"]
    run_sweep(genders)


if __name__ == "__main__":
    main()
