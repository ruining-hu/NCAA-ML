"""
predict_matchups.py

Generates all possible 2026 tournament matchups between seeded teams, with the
same feature columns as matchups_extended.csv (minus game-result columns like
ScoreDiff, DayNum, source).

Output
------
features/predict_matchups_2026.csv
features/predict_matchups_2026_normalized.csv

Usage
-----
    uv run python features/predict_matchups.py
"""

from itertools import combinations
from pathlib import Path

import pandas as pd

from constants import META_COLS
from matchups import _join_features, _get_round_of_match

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FEATURES = ROOT / "features"

SEASON = 2026


def _load_seeds(season: int) -> pd.DataFrame:
    """Load men's + women's tournament seeds for a given season."""
    men = pd.read_csv(DATA / "MNCAATourneySeeds.csv")
    women = pd.read_csv(DATA / "WNCAATourneySeeds.csv")
    seeds = pd.concat([men, women], ignore_index=True)
    return seeds[seeds["Season"] == season].reset_index(drop=True)


def _all_matchups(seeds: pd.DataFrame) -> pd.DataFrame:
    """Generate all pairwise matchups (lower TeamID as T1) within each gender."""
    men_ids = sorted(seeds.loc[seeds["TeamID"] < 2000, "TeamID"].tolist())
    women_ids = sorted(seeds.loc[seeds["TeamID"] >= 3000, "TeamID"].tolist())

    rows = []
    for ids in (men_ids, women_ids):
        for t1, t2 in combinations(ids, 2):
            rows.append({"Season": SEASON, "T1_TeamID": t1, "T2_TeamID": t2})

    return pd.DataFrame(rows)


def build_predict_matchups(team_features_path: Path | str | None = None) -> pd.DataFrame:
    """Build all 2026 matchups between seeded teams with full feature set."""
    seeds = _load_seeds(SEASON)
    matchups = _all_matchups(seeds)

    if team_features_path is None:
        team_features_path = FEATURES / "team_features.csv"
    team_features = pd.read_csv(team_features_path)

    matchups = _join_features(matchups, team_features)

    # Drop rows where either team is missing features
    matchups = matchups.dropna(subset=["T1_elo", "T2_elo"]).copy()

    # Seed-dependent features
    matchups["seed_diff"] = matchups["T1_seed"] - matchups["T2_seed"]
    has_seeds = matchups["T1_seed_str"].notna() & matchups["T2_seed_str"].notna()
    matchups.loc[has_seeds, "round"] = matchups.loc[has_seeds].apply(
        lambda r: _get_round_of_match(r["T1_seed_str"], r["T2_seed_str"]), axis=1
    )

    # Game location: women's R64/R32 (rounds 2-3) — seeds 1-4 host
    matchups["T1_loc"] = "N"
    women_early = (matchups["men_women"] == 0) & matchups["round"].isin([2, 3])
    matchups.loc[women_early & (matchups["T1_seed"] <= 4), "T1_loc"] = "H"
    matchups.loc[women_early & (matchups["T2_seed"] <= 4), "T1_loc"] = "A"

    # Symmetrize: add reversed view (T2 as T1, T1 as T2)
    matchups = _symmetrize(matchups)

    return matchups


_FLIP_LOC = {"H": "A", "A": "H", "N": "N"}


def _symmetrize(df: pd.DataFrame) -> pd.DataFrame:
    """Double the matchups by swapping T1/T2 and all their prefixed columns."""
    # Exclude T1_loc from the swap — it's handled separately
    t1_cols = [c for c in df.columns if c.startswith("T1_") and c != "T1_loc"]
    t2_cols = [c for c in df.columns if c.startswith("T2_")]

    rename = {}
    for c in t1_cols:
        rename[c] = "T2_" + c[3:]
    for c in t2_cols:
        rename[c] = "T1_" + c[3:]

    view2 = df.rename(columns=rename).copy()
    view2["seed_diff"] = -df["seed_diff"].values
    view2["T1_loc"] = df["T1_loc"].map(_FLIP_LOC).values

    return pd.concat([df, view2], ignore_index=True)


def _write(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
    print(f"Wrote {path}  ({df.shape[0]} rows, {df.shape[1]} cols)")
    nans = df.isna().sum()
    nans = nans[nans > 0]
    if len(nans):
        print(f"NaN counts:\n{nans}")


def main():
    df = build_predict_matchups(FEATURES / "team_features.csv")
    _write(df, FEATURES / "predict_matchups_2026.csv")

    df_norm = build_predict_matchups(FEATURES / "team_features_normalized.csv")
    _write(df_norm, FEATURES / "predict_matchups_2026_normalized.csv")


if __name__ == "__main__":
    main()
