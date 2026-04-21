"""
matchups.py

Builds per-matchup training data for NCAA tournament games (men's and women's).
Each tournament game is doubled: once with the winner as T1, once with the loser as T1.
Target is ScoreDiff (T1 score minus T2 score).

Output
------
features/matchups.csv              — NCAA tournament games only
features/matchups_extended.csv     — NCAA + secondary tournament (NIT, CBI, etc.) games
features/matchups_normalized.csv   — NCAA tournament, normalized features
features/matchups_extended_normalized.csv — extended, normalized features
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from constants import MEN_SEASON_START, WOMEN_SEASON_START

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FEATURES = ROOT / "features"


def load_tourney_results() -> pd.DataFrame:
    """Load and concat men's + women's tournament results with season filters."""
    men = pd.read_csv(DATA / "MNCAATourneyCompactResults.csv")
    women = pd.read_csv(DATA / "WNCAATourneyCompactResults.csv")
    men = men[men["Season"] >= MEN_SEASON_START]
    women = women[women["Season"] >= WOMEN_SEASON_START]
    return pd.concat([men, women], ignore_index=True)


def load_secondary_tourney_results() -> pd.DataFrame:
    """Load and concat men's + women's secondary tournament results with season filters."""
    men = pd.read_csv(DATA / "MSecondaryTourneyCompactResults.csv")
    women = pd.read_csv(DATA / "WSecondaryTourneyCompactResults.csv")
    men = men[men["Season"] >= MEN_SEASON_START]
    women = women[women["Season"] >= WOMEN_SEASON_START]
    return pd.concat([men, women], ignore_index=True)


def double_games(games: pd.DataFrame) -> pd.DataFrame:
    """Create two views per game (winner-as-T1 and loser-as-T1)."""
    keep = ["Season", "DayNum", "T1_TeamID", "T2_TeamID", "ScoreDiff", "T1_loc"]
    if "source" in games.columns:
        keep = keep + ["source"]

    _FLIP_LOC = {"H": "A", "A": "H", "N": "N"}

    view1 = games.assign(
        T1_TeamID=games["WTeamID"],
        T2_TeamID=games["LTeamID"],
        ScoreDiff=games["WScore"] - games["LScore"],
        T1_loc=games["WLoc"],
    )[keep]

    view2 = games.assign(
        T1_TeamID=games["LTeamID"],
        T2_TeamID=games["WTeamID"],
        ScoreDiff=games["LScore"] - games["WScore"],
        T1_loc=games["WLoc"].map(_FLIP_LOC),
    )[keep]

    return pd.concat([view1, view2], ignore_index=True)


# Bracket slot mapping: maps seed number → slot position within a region.
# Used to determine which round two same-region seeds would meet.
_SLOT_MAP = {
    1: 1, 16: 1, 8: 2, 9: 2, 5: 3, 12: 3, 4: 4, 13: 4,
    6: 5, 11: 5, 3: 6, 14: 6, 7: 7, 10: 7, 2: 8, 15: 8,
}

# Bracket sides: regions on the same side meet in the Final Four (round 6),
# regions on opposite sides meet in the Championship (round 7).
_SAME_SIDE = {frozenset(("W", "X")), frozenset(("Y", "Z"))}


def _get_round_of_match(t1_seed_str: str, t2_seed_str: str) -> int:
    """
    Predict the earliest tournament round two seeded teams would meet.

    Returns 1–7:
      1 = First Four (play-in), 2–5 = regional rounds (R64–Elite Eight),
      6 = Final Four, 7 = Championship.
    """
    region1, region2 = t1_seed_str[0], t2_seed_str[0]
    seed_num1 = int(t1_seed_str[1:3])
    seed_num2 = int(t2_seed_str[1:3])

    # First Four: same 3-char prefix (e.g. "W16a" vs "W16b")
    if t1_seed_str[:3] == t2_seed_str[:3] and (len(t1_seed_str) > 3 or len(t2_seed_str) > 3):
        return 1

    if region1 == region2:
        # Same region: determine round from bracket slot positions
        slot1 = _SLOT_MAP.get(seed_num1, 0)
        slot2 = _SLOT_MAP.get(seed_num2, 0)
        if slot1 == 0 or slot2 == 0:
            return 2  # fallback for unexpected seeds
        # Find the round where slots converge
        for rd in range(2, 6):
            # In round rd, slots that share the same ceil(slot / 2^(rd-2)) group play
            if (slot1 - 1) // (2 ** (rd - 2)) == (slot2 - 1) // (2 ** (rd - 2)):
                return rd
        return 5  # regional final
    else:
        # Different regions
        if frozenset((region1, region2)) in _SAME_SIDE:
            return 6  # Final Four
        else:
            return 7  # Championship


def _join_features(
    matchups: pd.DataFrame, team_features: pd.DataFrame
) -> pd.DataFrame:
    """Join team features for T1 and T2 onto a doubled-games DataFrame."""
    # men_women is a per-game attribute (not per-team), so keep it as a single column
    shared_cols = ["men_women"]
    per_team_cols = [c for c in team_features.columns if c not in ("Season", "TeamID") and c not in shared_cols]

    # Join T1 features
    t1 = team_features.rename(columns={c: f"T1_{c}" for c in per_team_cols})
    matchups = matchups.merge(
        t1, left_on=["Season", "T1_TeamID"], right_on=["Season", "TeamID"], how="left"
    ).drop(columns=["TeamID"])

    # Join T2 features (drop men_women to avoid duplication)
    t2 = team_features.drop(columns=shared_cols).rename(columns={c: f"T2_{c}" for c in per_team_cols})
    matchups = matchups.merge(
        t2, left_on=["Season", "T2_TeamID"], right_on=["Season", "TeamID"], how="left"
    ).drop(columns=["TeamID"])

    # Defragment after repeated merges
    matchups = matchups.copy()

    # Laplace-smoothed head-to-head win percentage from regular season
    matchups["h2h_win_pct"] = _compute_h2h(matchups)

    return matchups


def build_matchups(team_features_path: Path | str | None = None) -> pd.DataFrame:
    """Build matchup dataset for NCAA tournament games."""
    games = load_tourney_results()
    matchups = double_games(games)

    if team_features_path is None:
        team_features_path = FEATURES / "team_features.csv"
    team_features = pd.read_csv(team_features_path)

    matchups = _join_features(matchups, team_features)

    # Derived matchup features (seed-dependent — all NCAA tourney teams have seeds)
    matchups["seed_diff"] = matchups["T1_seed"] - matchups["T2_seed"]
    matchups["round"] = matchups.apply(
        lambda r: _get_round_of_match(r["T1_seed_str"], r["T2_seed_str"]), axis=1
    )

    return matchups


def build_extended_matchups(team_features_path: Path | str | None = None) -> pd.DataFrame:
    """Build matchup dataset for NCAA + secondary tournament games.

    Secondary tourney teams may not have seeds, so seed_diff and round are
    NaN for those games. Only games where both teams have features (i.e. are
    in team_features) are kept.
    """
    ncaa_games = load_tourney_results()
    ncaa_games["source"] = "ncaa"

    secondary_games = load_secondary_tourney_results()
    secondary_games = secondary_games.rename(columns={"SecondaryTourney": "source"})

    # Keep only shared columns
    shared = ["Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc", "source"]
    all_games = pd.concat([ncaa_games[shared], secondary_games[shared]], ignore_index=True)
    matchups = double_games(all_games)

    if team_features_path is None:
        team_features_path = FEATURES / "team_features.csv"
    team_features = pd.read_csv(team_features_path)

    matchups = _join_features(matchups, team_features)

    # Drop rows where either team is missing features entirely (not in team_features)
    matchups = matchups.dropna(subset=["T1_elo", "T2_elo"]).copy()

    # Seed-dependent features — NaN for unseeded (secondary tourney) teams
    matchups["seed_diff"] = matchups["T1_seed"] - matchups["T2_seed"]
    has_seeds = matchups["T1_seed_str"].notna() & matchups["T2_seed_str"].notna()
    matchups.loc[has_seeds, "round"] = matchups.loc[has_seeds].apply(
        lambda r: _get_round_of_match(r["T1_seed_str"], r["T2_seed_str"]), axis=1
    )

    return matchups


def _compute_h2h(matchups: pd.DataFrame) -> pd.Series:
    """
    For each tournament matchup, compute the regular-season head-to-head
    win percentage of T1 vs T2 with Laplace smoothing (prior [1,1] → 0.5
    when teams never met).
    """
    # Load regular season results (both genders)
    men = pd.read_csv(DATA / "MRegularSeasonCompactResults.csv")
    women = pd.read_csv(DATA / "WRegularSeasonCompactResults.csv")
    reg = pd.concat([
        men[men["Season"] >= MEN_SEASON_START],
        women[women["Season"] >= WOMEN_SEASON_START],
    ], ignore_index=True)

    # Build dict: "season_t1_t2" → [wins_for_t1, losses_for_t1] with Laplace prior
    h2h = defaultdict(lambda: [1, 1])
    for _, row in reg.iterrows():
        s, w, l = int(row["Season"]), int(row["WTeamID"]), int(row["LTeamID"])
        h2h[f"{s}_{w}_{l}"][0] += 1  # w beat l
        h2h[f"{s}_{l}_{w}"][1] += 1  # l lost to w

    # Map to matchups
    keys = (
        matchups["Season"].astype(str) + "_"
        + matchups["T1_TeamID"].astype(str) + "_"
        + matchups["T2_TeamID"].astype(str)
    )
    return keys.map(lambda k: h2h[k][0] / (h2h[k][0] + h2h[k][1]))


_MEN_CONFIG = dict(
    features=["T1_elo", "T1_quality", "T2_elo", "T2_quality"],
    categorical=[],
    alpha=0.0,
)

_WOMEN_CONFIG = dict(
    features=[
        "T1_elo", "T1_quality", "T1_win_quality", "T1_loss_quality",
        "T2_elo", "T2_quality", "T2_win_quality", "T2_loss_quality",
        "T1_loc", "T1_conf_quality", "T2_conf_quality",
    ],
    categorical=["T1_loc"],
    alpha=100.0,
)


def _build_pipeline(numeric_cols, categorical_cols, alpha):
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
    return Pipeline([("pre", preprocessor), ("reg", Ridge(alpha=alpha))])


def _loso_predict(pred_df, train_df, config):
    """Leave-one-season-out predictions. Returns array aligned to pred_df."""
    features = config["features"]
    categorical = config["categorical"]
    numeric = [c for c in features if c not in categorical]
    alpha = config["alpha"]

    preds = np.full(len(pred_df), np.nan)
    for season in pred_df["Season"].unique():
        val_mask = pred_df["Season"] == season
        train_mask = train_df["Season"] != season

        pipe = _build_pipeline(numeric, categorical, alpha)
        pipe.fit(train_df.loc[train_mask, features], train_df.loc[train_mask, "ScoreDiff"])
        preds[val_mask.values] = pipe.predict(pred_df.loc[val_mask, features])

    return preds


def _add_linear_pred(df, train_df, config_men, config_women):
    """Compute LOSO linear predictions for men and women, return Series aligned to df."""
    preds = pd.Series(np.nan, index=df.index)

    for gender, config in [(1, config_men), (0, config_women)]:
        pred_mask = df["men_women"] == gender
        train_mask = train_df["men_women"] == gender
        if pred_mask.any():
            preds[pred_mask] = _loso_predict(
                df[pred_mask], train_df[train_mask], config
            )

    return preds


def _write(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
    print(f"Wrote {path}  ({df.shape[0]} rows, {df.shape[1]} cols)")
    nans = df.isna().sum()
    nans = nans[nans > 0]
    if len(nans):
        print(f"NaN counts:\n{nans}")


def main():
    # NCAA tournament matchups
    matchups = build_matchups(FEATURES / "team_features.csv")
    matchups_norm = build_matchups(FEATURES / "team_features_normalized.csv")

    # Extended: NCAA + secondary tournaments
    ext = build_extended_matchups(FEATURES / "team_features.csv")
    ext_norm = build_extended_matchups(FEATURES / "team_features_normalized.csv")

    # LOSO linear predictions (train on raw extended, predict on all rows)
    print("Computing LOSO linear predictions...")
    ncaa_pred = _add_linear_pred(matchups, ext, _MEN_CONFIG, _WOMEN_CONFIG)
    matchups["linear_pred"] = ncaa_pred.values
    matchups_norm["linear_pred"] = ncaa_pred.values

    ext_pred = _add_linear_pred(ext, ext, _MEN_CONFIG, _WOMEN_CONFIG)
    ext["linear_pred"] = ext_pred.values
    ext_norm["linear_pred"] = ext_pred.values

    # Out-of-season score diff predictions from external model
    oos = pd.read_csv(ROOT / "external_data" / "oos_scorediff_predictions_new.csv")
    oos = oos[["Season", "T1_TeamID", "T2_TeamID", "oos_pred"]].drop_duplicates(
        subset=["Season", "T1_TeamID", "T2_TeamID"]
    )
    for df in (matchups, matchups_norm, ext, ext_norm):
        merged = df[["Season", "T1_TeamID", "T2_TeamID"]].merge(
            oos, on=["Season", "T1_TeamID", "T2_TeamID"], how="left"
        )
        df["oos_pred"] = merged["oos_pred"].values

    _write(matchups, FEATURES / "matchups.csv")
    _write(matchups_norm, FEATURES / "matchups_normalized.csv")
    _write(ext, FEATURES / "matchups_extended.csv")
    _write(ext_norm, FEATURES / "matchups_extended_normalized.csv")


if __name__ == "__main__":
    main()
