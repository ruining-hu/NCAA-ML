"""
engineer.py

Computes per-team, per-season features for the NCAA March ML Mania competition,
following the approach from the Vilnius NCAA notebook.

Output
------
team_features : pd.DataFrame
    One row per (Season, TeamID). Columns:

    Meta
        seed          - tournament seed number (1 = best)
        men_women     - 1 if men's team, 0 if women's

    Regular-season box score averages (own)
        avg_score     - points scored
        avg_fgm       - field goals made
        avg_fga       - field goals attempted
        avg_fg3m      - 3-point field goals made
        avg_fg3a      - 3-point field goals attempted
        avg_ftm       - free throws made
        avg_fta       - free throws attempted
        avg_oreb      - offensive rebounds
        avg_dreb      - defensive rebounds
        avg_ast       - assists
        avg_tov       - turnovers
        avg_stl       - steals
        avg_blk       - blocks
        avg_pf        - personal fouls

    Regular-season box score averages (opponent, per game faced)
        avg_opp_score, avg_opp_fgm, avg_opp_fga, avg_opp_fg3m, avg_opp_fg3a,
        avg_opp_ftm,  avg_opp_fta,  avg_opp_oreb, avg_opp_dreb, avg_opp_ast,
        avg_opp_tov,  avg_opp_stl,  avg_opp_blk,  avg_opp_pf

    Composite
        avg_margin      - average regular-season point differential
        avg_win_margin  - average point differential in wins (positive)
        avg_lose_margin - average point differential in losses (negative)
        elo             - end-of-regular-season Elo rating
        avg_home_elo_gain - mean Elo gain per home game (home-court strength)
        quality         - GLM-derived team strength coefficient
        win_quality     - GLM strength from wins-only (T1/winner side coefficient)
        loss_quality    - GLM strength from wins-only (T2/loser side coefficient)
        conf_quality    - GLM conference strength (fitted on conference abbreviations)

    Opponent box score change (defensive impact)
        avg_opp_score_change, avg_opp_fgm_change, ... (one per opponent stat)
        Measures how opponents perform *relative to their season average* against
        this team. Negative = opponents score less than usual (good defense).

    Form / situational
        win_ratio_14d   - win rate in last 14 days of regular season (DayNum > 118)
        sos_win_rate    - strength-of-schedule adjusted win rate (wins weighted by
                          opponent's raw win rate)
"""

import pandas as pd
import statsmodels.api as sm
import tqdm

from constants import MEN_SEASON_START, WOMEN_SEASON_START

DATA_DIR = "./data"
EXTERNAL_DIR = "./external_data"
MIN_SEASON_M = MEN_SEASON_START
MIN_SEASON_W = WOMEN_SEASON_START

# Raw stat column suffixes (without W/L prefix) and their feature names.
_STAT_SUFFIXES = {
    "Score": "score",
    "FGM":   "fgm",   "FGA":  "fga",
    "FGM3":  "fg3m",  "FGA3": "fg3a",
    "FTM":   "ftm",   "FTA":  "fta",
    "OR":    "oreb",  "DR":   "dreb",
    "Ast":   "ast",   "TO":   "tov",
    "Stl":   "stl",   "Blk":  "blk",
    "PF":    "pf",
}

_RAW_STAT_SUFFIXES = list(_STAT_SUFFIXES.keys())


# =============================================================================
# Load raw data
# =============================================================================

M_regular = pd.read_csv(f"{DATA_DIR}/MRegularSeasonDetailedResults.csv")
W_regular = pd.read_csv(f"{DATA_DIR}/WRegularSeasonDetailedResults.csv")
M_seeds   = pd.read_csv(f"{DATA_DIR}/MNCAATourneySeeds.csv")
W_seeds   = pd.read_csv(f"{DATA_DIR}/WNCAATourneySeeds.csv")

regular_results = pd.concat([
    M_regular[M_regular["Season"] >= MIN_SEASON_M],
    W_regular[W_regular["Season"] >= MIN_SEASON_W],
], ignore_index=True)
seeds_raw = pd.concat([
    M_seeds[M_seeds["Season"] >= MIN_SEASON_M],
    W_seeds[W_seeds["Season"] >= MIN_SEASON_W],
], ignore_index=True)

M_confs = pd.read_csv(f"{DATA_DIR}/MTeamConferences.csv")
W_confs = pd.read_csv(f"{DATA_DIR}/WTeamConferences.csv")
conf_data = pd.concat([
    M_confs[M_confs["Season"] >= MIN_SEASON_M],
    W_confs[W_confs["Season"] >= MIN_SEASON_W],
], ignore_index=True)

M_sec_teams = pd.read_csv(f"{DATA_DIR}/MSecondaryTourneyTeams.csv")
W_sec_teams = pd.read_csv(f"{DATA_DIR}/WSecondaryTourneyTeams.csv")
secondary_teams = pd.concat([
    M_sec_teams[M_sec_teams["Season"] >= MIN_SEASON_M],
    W_sec_teams[W_sec_teams["Season"] >= MIN_SEASON_W],
], ignore_index=True)[["Season", "TeamID"]].drop_duplicates()


# =============================================================================
# Normalize game length (overtime adjustment)
# =============================================================================

def normalize_game_length(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize box-score stats to a 40-minute baseline so that overtime games
    are comparable to regulation games (each OT period adds 5 min).

    Returns a copy of the DataFrame with W* and L* stat columns adjusted.
    """
    w_cols = [f"W{s}" for s in _RAW_STAT_SUFFIXES]
    l_cols = [f"L{s}" for s in _RAW_STAT_SUFFIXES]
    stat_cols = w_cols + l_cols

    df = df.copy()
    game_length_factor = (40 + 5 * df["NumOT"]) / 40
    for col in stat_cols:
        df[col] = df[col] / game_length_factor
    return df


regular_data = normalize_game_length(regular_results)


# =============================================================================
# Feature 1: Tournament seed
# =============================================================================

seeds = seeds_raw.copy()
seeds["seed"] = seeds["Seed"].apply(lambda x: int(x[1:3]))
seeds["seed_str"] = seeds["Seed"]  # keep full string e.g. "W01"
seed_features = seeds[["Season", "TeamID", "seed", "seed_str"]].copy()


# =============================================================================
# Feature 2: Regular season box score averages
# =============================================================================
# For each team in each season, compute mean own and opponent stats across all
# regular-season games. Each game contributes one row per team: the team sees
# its own stats as "own" and the opponent's stats as "opp".

def compute_box_averages(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build per-team per-season average box-score stats (own and opponent).

    Creates two views of each game (winner perspective and loser perspective),
    concatenates them, then groups by (Season, TeamID) to get means.
    """
    own_rename = {f"W{s}": f"own_{feat}" for s, feat in _STAT_SUFFIXES.items()}
    opp_rename = {f"L{s}": f"opp_{feat}" for s, feat in _STAT_SUFFIXES.items()}

    as_winner = df[["Season", "WTeamID"] + list(own_rename) + list(opp_rename)].rename(
        columns={"WTeamID": "TeamID", **own_rename, **opp_rename}
    )

    # For losers: L-cols are own, W-cols are opp
    own_rename_l = {f"L{s}": f"own_{feat}" for s, feat in _STAT_SUFFIXES.items()}
    opp_rename_l = {f"W{s}": f"opp_{feat}" for s, feat in _STAT_SUFFIXES.items()}

    as_loser = df[["Season", "LTeamID"] + list(own_rename_l) + list(opp_rename_l)].rename(
        columns={"LTeamID": "TeamID", **own_rename_l, **opp_rename_l}
    )

    combined = pd.concat([as_winner, as_loser], ignore_index=True)

    # Compute point diff per row for avg_margin
    combined["own_margin"] = combined["own_score"] - combined["opp_score"]

    agg_cols = [c for c in combined.columns if c.startswith("own_") or c.startswith("opp_")]
    avgs = combined.groupby(["Season", "TeamID"])[agg_cols].mean().reset_index()

    # Rename own_* → avg_*, opp_* → avg_opp_*
    rename_map = {}
    for col in agg_cols:
        if col == "own_margin":
            rename_map[col] = "avg_margin"
        elif col.startswith("own_"):
            rename_map[col] = f"avg_{col[4:]}"
        elif col.startswith("opp_"):
            rename_map[col] = f"avg_opp_{col[4:]}"
    avgs = avgs.rename(columns=rename_map)

    return avgs


season_avgs = compute_box_averages(regular_data)


# =============================================================================
# Feature 2b: Opponent box score change (defensive impact)
# =============================================================================
# For each game, compute how the opponent performed relative to their own
# season average. Average these deltas per team → negative means opponents
# score less than usual (good defense).

def compute_opp_change(df: pd.DataFrame, season_avgs: pd.DataFrame) -> pd.DataFrame:
    """
    For each game, compute opponent_stat - opponent_season_avg for every
    opponent box score stat, then average per (Season, TeamID).
    """
    opp_avg_cols = [c for c in season_avgs.columns if c.startswith("avg_opp_")]
    # We need the raw opponent stats keyed by opponent TeamID's season averages.
    # The season_avgs table has avg_<stat> for each team's own stats — those are
    # what we compare against when the team appears as an opponent.
    own_avg_cols = [c for c in season_avgs.columns if c.startswith("avg_") and not c.startswith("avg_opp_") and c != "avg_margin"]

    # Build per-game views with opponent's own-stat season averages joined
    own_rename = {f"W{s}": f"opp_{feat}" for s, feat in _STAT_SUFFIXES.items()}
    opp_rename_l = {f"L{s}": f"opp_{feat}" for s, feat in _STAT_SUFFIXES.items()}

    # As winner: opponent is loser
    as_winner = df[["Season", "WTeamID", "LTeamID"] + [f"L{s}" for s in _RAW_STAT_SUFFIXES]].copy()
    as_winner = as_winner.rename(columns={"WTeamID": "TeamID", "LTeamID": "OppID"})
    as_winner = as_winner.rename(columns={f"L{s}": f"opp_{feat}" for s, feat in _STAT_SUFFIXES.items()})

    # As loser: opponent is winner
    as_loser = df[["Season", "LTeamID", "WTeamID"] + [f"W{s}" for s in _RAW_STAT_SUFFIXES]].copy()
    as_loser = as_loser.rename(columns={"LTeamID": "TeamID", "WTeamID": "OppID"})
    as_loser = as_loser.rename(columns={f"W{s}": f"opp_{feat}" for s, feat in _STAT_SUFFIXES.items()})

    combined = pd.concat([as_winner, as_loser], ignore_index=True)

    # Join opponent's season averages (own stats) to compute change
    opp_season = season_avgs[["Season", "TeamID"] + list(own_avg_cols)].copy()
    opp_season = opp_season.rename(columns={"TeamID": "OppID"})
    # Rename avg_<stat> → opp_avg_<stat> for the join
    opp_season = opp_season.rename(columns={c: f"opp_{c}" for c in own_avg_cols})

    combined = combined.merge(opp_season, on=["Season", "OppID"], how="left")

    # Compute change: actual opponent stat - opponent's season average
    opp_stat_cols = [f"opp_{feat}" for feat in _STAT_SUFFIXES.values()]
    change_cols = []
    for feat in _STAT_SUFFIXES.values():
        col_actual = f"opp_{feat}"
        col_avg = f"opp_avg_{feat}"
        col_change = f"avg_opp_{feat}_change"
        combined[col_change] = combined[col_actual] - combined[col_avg]
        change_cols.append(col_change)

    return combined.groupby(["Season", "TeamID"])[change_cols].mean().reset_index()


opp_change_features = compute_opp_change(regular_data, season_avgs)


# =============================================================================
# Feature 3: Win/loss margin averages
# =============================================================================
# avg_win_margin : mean point differential across games the team won (positive)
# avg_lose_margin: mean point differential across games the team lost (negative)

def compute_margin_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute average win margin and average loss margin per team per season."""
    df = df.copy()
    df["margin"] = df["WScore"] - df["LScore"]

    win_margins = (
        df.groupby(["Season", "WTeamID"])["margin"]
        .mean()
        .reset_index()
        .rename(columns={"WTeamID": "TeamID", "margin": "avg_win_margin"})
    )

    lose_margins = (
        df.groupby(["Season", "LTeamID"])
        .apply(lambda g: -(g["margin"].mean()), include_groups=False)
        .reset_index()
        .rename(columns={"LTeamID": "TeamID", 0: "avg_lose_margin"})
    )

    return win_margins, lose_margins


win_margin_features, lose_margin_features = compute_margin_features(regular_data)


# =============================================================================
# Feature 3b: Win ratio last 14 days
# =============================================================================
# Win rate computed only from games in the last ~14 days (DayNum > 118).

def compute_win_ratio_14d(df: pd.DataFrame) -> pd.DataFrame:
    late = df[df["DayNum"] > 118].copy()

    # Winner perspective
    w = late[["Season", "WTeamID"]].assign(win=1).rename(columns={"WTeamID": "TeamID"})
    # Loser perspective
    l = late[["Season", "LTeamID"]].assign(win=0).rename(columns={"LTeamID": "TeamID"})
    combined = pd.concat([w, l], ignore_index=True)

    result = combined.groupby(["Season", "TeamID"])["win"].mean().reset_index()
    result = result.rename(columns={"win": "win_ratio_14d"})
    return result


win_ratio_14d_features = compute_win_ratio_14d(regular_data)


# =============================================================================
# Feature 3c: SOS-adjusted win rate
# =============================================================================
# Two-pass: first compute raw win rate per team, then for each win credit the
# opponent's win rate instead of a flat 1.0. Losses still count as 0.

def compute_sos_win_rate(df: pd.DataFrame) -> pd.DataFrame:
    # Pass 1: raw win rate
    w = df[["Season", "WTeamID"]].assign(win=1).rename(columns={"WTeamID": "TeamID"})
    l = df[["Season", "LTeamID"]].assign(win=0).rename(columns={"LTeamID": "TeamID"})
    raw = pd.concat([w, l], ignore_index=True)
    raw_wr = raw.groupby(["Season", "TeamID"])["win"].mean()

    # Pass 2: weight wins by opponent win rate
    # Winner: gets credit = opponent's raw win rate
    wins = df[["Season", "WTeamID", "LTeamID"]].copy()
    wins["key"] = list(zip(wins["Season"], wins["LTeamID"]))
    wins["credit"] = wins["key"].map(raw_wr)
    wins = wins.rename(columns={"WTeamID": "TeamID"})[["Season", "TeamID", "credit"]]

    # Loser: credit = 0
    losses = df[["Season", "LTeamID"]].copy().rename(columns={"LTeamID": "TeamID"})
    losses["credit"] = 0.0

    combined = pd.concat([wins, losses], ignore_index=True)
    result = combined.groupby(["Season", "TeamID"])["credit"].mean().reset_index()
    result = result.rename(columns={"credit": "sos_win_rate"})
    return result


sos_win_rate_features = compute_sos_win_rate(regular_data)


# =============================================================================
# Feature 4: End-of-regular-season Elo rating
# =============================================================================
# Elo is a running skill rating updated after every regular season game.
#
# After each game:
#   winner_elo += K * (1 - expected_win_prob)   <- less gain if win was expected
#   loser_elo  -= K * (1 - expected_win_prob)   <- less loss if loss was expected
#
# expected_win_prob uses the current Elo gap (logistic formula).
# All teams start at BASE_ELO at the beginning of each season (no carry-over).
# Higher end-of-season Elo = stronger team heading into the tournament.

BASE_ELO  = 1000  # starting rating for every team each season
ELO_WIDTH = 400   # a 400-point gap gives ~91% expected win probability
K_FACTOR  = 100   # how aggressively each result shifts ratings


def expected_win_prob(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1 + 10 ** ((elo_b - elo_a) / ELO_WIDTH))


def update_elo(winner_elo: float, loser_elo: float) -> tuple:
    change = K_FACTOR * (1 - expected_win_prob(winner_elo, loser_elo))
    return winner_elo + change, loser_elo - change


elo_records = []
elo_game_records = []  # per-game Elo changes for home-court feature
for season in sorted(regular_data["Season"].unique()):
    games = (
        regular_data[regular_data["Season"] == season]
        .sort_values("DayNum")
        .reset_index(drop=True)
    )

    teams = set(games["WTeamID"]) | set(games["LTeamID"])
    elo   = {team: BASE_ELO for team in teams}

    for _, row in games.iterrows():
        winner, loser = int(row["WTeamID"]), int(row["LTeamID"])
        old_w, old_l = elo[winner], elo[loser]
        elo[winner], elo[loser] = update_elo(old_w, old_l)
        w_gain = elo[winner] - old_w  # positive for winner
        l_gain = elo[loser] - old_l   # negative for loser
        wloc = row["WLoc"]
        # Winner was at home
        if wloc == "H":
            elo_game_records.append({"Season": season, "TeamID": winner, "home_elo_gain": w_gain})
        # Loser was at home (WLoc == "A" means away for winner → home for loser)
        elif wloc == "A":
            elo_game_records.append({"Season": season, "TeamID": loser, "home_elo_gain": l_gain})

    for team, rating in elo.items():
        elo_records.append({"Season": season, "TeamID": team, "elo": rating})

elo_features = pd.DataFrame(elo_records)

# Feature 4b: Average Elo gain in home games
# Captures how well a team performs at home relative to Elo expectations.
home_elo_df = pd.DataFrame(elo_game_records)
home_elo_features = (
    home_elo_df.groupby(["Season", "TeamID"])["home_elo_gain"]
    .mean()
    .reset_index()
    .rename(columns={"home_elo_gain": "avg_home_elo_gain"})
)


# =============================================================================
# Feature 5: GLM team quality
# =============================================================================
# Fit one linear regression per (season, gender):
#
#   PointDiff ~ -1 + T1_TeamID + T2_TeamID    (no intercept, symmetrized data)
#
# The raw data has one row per game (WTeamID, LTeamID, PointDiff > 0).
# For the overall `quality` feature we symmetrize: each game produces two rows
# (forward: W→T1, L→T2, +diff; reverse: L→T1, W→T2, -diff) so every team's
# coefficient reflects all its games — wins and losses alike.
#
# Every team that played a regular-season game gets its own coefficient —
# no filtering or collapsing into a dummy variable.

# Build GLM input: keep W/L columns as-is (no premature T1/T2 renaming)
glm_data = regular_data[["Season", "WTeamID", "LTeamID", "WScore", "LScore"]].copy()
glm_data["PointDiff"] = glm_data["WScore"] - glm_data["LScore"]
glm_data["men_women"] = glm_data["WTeamID"].apply(lambda t: int(str(t).startswith("1")))
glm_data["WTeamID"] = glm_data["WTeamID"].astype(str)
glm_data["LTeamID"] = glm_data["LTeamID"].astype(str)


def fit_glm_quality(season: int, gender: int) -> pd.DataFrame:
    """
    Fit the GLM for one season + gender combination.
    Returns a DataFrame of (Season, TeamID, quality).

    Symmetrizes the data: each game becomes two rows (TeamA vs TeamB with
    +PointDiff, and TeamB vs TeamA with -PointDiff) so every team gets a
    single coefficient reflecting all its games — wins and losses alike.
    """
    df = glm_data.loc[(glm_data["Season"] == season) & (glm_data["men_women"] == gender)]
    if df.empty:
        return pd.DataFrame()

    # Symmetrize: create T1/T2 view from both directions
    forward = pd.DataFrame({
        "T1_TeamID": df["WTeamID"].values,
        "T2_TeamID": df["LTeamID"].values,
        "PointDiff": df["PointDiff"].values,
    })
    reverse = pd.DataFrame({
        "T1_TeamID": df["LTeamID"].values,
        "T2_TeamID": df["WTeamID"].values,
        "PointDiff": -df["PointDiff"].values,
    })
    sym = pd.concat([forward, reverse], ignore_index=True)

    try:
        result = sm.GLM.from_formula(
            "PointDiff ~ -1 + T1_TeamID + T2_TeamID",
            data=sym,
            family=sm.families.Gaussian(),
        ).fit(disp=False)
    except Exception:
        return pd.DataFrame()

    params = result.params.rename_axis("term").reset_index(name="coef")
    t1 = params[params["term"].str.startswith("T1_TeamID")].copy()
    t1["TeamID"] = t1["term"].str.extract(r"T1_TeamID\[(?:T\.)?(\d+)\]")[0].astype(int)

    return pd.DataFrame({
        "Season":  season,
        "TeamID":  t1["TeamID"].values,
        "quality": t1["coef"].values,
    })


glm_records = []
seasons = sorted(seeds_raw["Season"].unique())
for season in tqdm.tqdm(seasons, desc="Fitting GLM quality"):
    if season >= 2010:  # women's detailed results available from 2010
        glm_records.append(fit_glm_quality(season, gender=0))
    if season >= 2003:  # men's detailed results available from 2003
        glm_records.append(fit_glm_quality(season, gender=1))

glm_features = pd.concat([r for r in glm_records if not r.empty], ignore_index=True)


# =============================================================================
# Feature 5b: Win-only / loss-only GLM quality
# =============================================================================
# Same formula as Feature 5 but on non-symmetrized (W/L) data. The WTeamID
# coefficient gives win_quality; the LTeamID coefficient gives loss_quality.

def fit_winloss_glm(season: int, gender: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fit GLM on non-symmetrized (W/L) data. The WTeamID coefficient captures
    win_quality; the LTeamID coefficient captures loss_quality.
    """
    df = glm_data.loc[
        (glm_data["Season"] == season) & (glm_data["men_women"] == gender)
    ]
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    try:
        result = sm.GLM.from_formula(
            "PointDiff ~ -1 + WTeamID + LTeamID",
            data=df,
            family=sm.families.Gaussian(),
        ).fit(disp=False)
    except Exception:
        return pd.DataFrame(), pd.DataFrame()

    params = result.params.rename_axis("term").reset_index(name="coef")

    w = params[params["term"].str.startswith("WTeamID")].copy()
    w["TeamID"] = w["term"].str.extract(r"WTeamID\[(?:T\.)?(\d+)\]")[0].astype(int)
    win_q = w[["TeamID"]].assign(Season=season, win_quality=w["coef"].values)

    l = params[params["term"].str.startswith("LTeamID")].copy()
    l["TeamID"] = l["term"].str.extract(r"LTeamID\[(?:T\.)?(\d+)\]")[0].astype(int)
    loss_q = l[["TeamID"]].assign(Season=season, loss_quality=l["coef"].values)

    return win_q, loss_q


wl_glm_records_win = []
wl_glm_records_loss = []
for season in tqdm.tqdm(seasons, desc="Fitting win/loss GLM"):
    if season >= 2010:
        wq, lq = fit_winloss_glm(season, gender=0)
        wl_glm_records_win.append(wq)
        wl_glm_records_loss.append(lq)
    if season >= 2003:
        wq, lq = fit_winloss_glm(season, gender=1)
        wl_glm_records_win.append(wq)
        wl_glm_records_loss.append(lq)

win_quality_features = pd.concat([r for r in wl_glm_records_win if not r.empty], ignore_index=True)
loss_quality_features = pd.concat([r for r in wl_glm_records_loss if not r.empty], ignore_index=True)


# =============================================================================
# Feature 5c: GLM conference quality
# =============================================================================
# Same GLM approach as team quality but fitted on conference abbreviations.
# Conferences are aggregates with ~30-35 levels. Intra-conference games
# naturally cancel out in the symmetrized regression.

conf_glm_data = regular_data[["Season", "WTeamID", "LTeamID", "WScore", "LScore"]].copy()
conf_glm_data["PointDiff"] = conf_glm_data["WScore"] - conf_glm_data["LScore"]
conf_glm_data["men_women"] = conf_glm_data["WTeamID"].apply(lambda t: int(str(t).startswith("1")))

# Map team IDs to conference abbreviations
conf_glm_data = conf_glm_data.merge(
    conf_data.rename(columns={"TeamID": "WTeamID", "ConfAbbrev": "WConf"}),
    on=["Season", "WTeamID"], how="left",
)
conf_glm_data = conf_glm_data.merge(
    conf_data.rename(columns={"TeamID": "LTeamID", "ConfAbbrev": "LConf"}),
    on=["Season", "LTeamID"], how="left",
)
# Drop rows where conference is unknown
conf_glm_data = conf_glm_data.dropna(subset=["WConf", "LConf"])


def fit_conf_glm(season: int, gender: int) -> pd.DataFrame:
    """
    Fit GLM on conference-level data for one season + gender.
    Returns DataFrame of (Season, ConfAbbrev, conf_quality).
    """
    df = conf_glm_data.loc[
        (conf_glm_data["Season"] == season) & (conf_glm_data["men_women"] == gender)
    ]
    if df.empty:
        return pd.DataFrame()

    # Symmetrize
    forward = pd.DataFrame({
        "T1_Conf": df["WConf"].values,
        "T2_Conf": df["LConf"].values,
        "PointDiff": df["PointDiff"].values,
    })
    reverse = pd.DataFrame({
        "T1_Conf": df["LConf"].values,
        "T2_Conf": df["WConf"].values,
        "PointDiff": -df["PointDiff"].values,
    })
    sym = pd.concat([forward, reverse], ignore_index=True)

    try:
        result = sm.GLM.from_formula(
            "PointDiff ~ -1 + T1_Conf + T2_Conf",
            data=sym,
            family=sm.families.Gaussian(),
        ).fit(disp=False)
    except Exception:
        return pd.DataFrame()

    params = result.params
    t1_params = params[params.index.str.startswith("T1_Conf")]

    return pd.DataFrame({
        "Season": season,
        "men_women": gender,
        "ConfAbbrev": t1_params.index.str.extract(r"T1_Conf\[(?:T\.)?(.+)\]")[0].values,
        "conf_quality": t1_params.values,
    })


conf_glm_records = []
for season in tqdm.tqdm(seasons, desc="Fitting conf GLM"):
    if season >= 2010:
        conf_glm_records.append(fit_conf_glm(season, gender=0))
    if season >= 2003:
        conf_glm_records.append(fit_conf_glm(season, gender=1))

conf_quality_by_conf = pd.concat(
    [r for r in conf_glm_records if not r.empty], ignore_index=True
)

# Map conference coefficients back to teams (join on gender to avoid cross-join
# between men's and women's conferences that share the same abbreviation)
conf_data_g = conf_data.copy()
conf_data_g["men_women"] = conf_data_g["TeamID"].apply(lambda t: int(str(t).startswith("1")))
conf_quality_features = conf_data_g.merge(
    conf_quality_by_conf, on=["Season", "ConfAbbrev", "men_women"], how="left"
)[["Season", "TeamID", "conf_quality"]]


# =============================================================================
# Feature 6: March Madness experience (top-5 players' cumulative tournament minutes)
# =============================================================================
# Total prior March Madness playtime (minutes) of a team's five most experienced
# players. Higher values indicate deeper tournament experience on the roster.

M_exp = pd.read_csv(f"{EXTERNAL_DIR}/MMMEXP5.csv")
W_exp = pd.read_csv(f"{EXTERNAL_DIR}/WMMEXP5.csv")
exp_features = pd.concat([M_exp, W_exp], ignore_index=True)
exp_features = exp_features.rename(columns={"season": "Season", "Team ID": "TeamID", "MMEXP5": "mm_exp5"})


# =============================================================================
# Feature 7: Team encoder outputs (ability + style embeddings)
# =============================================================================
# Pre-trained encoder outputs capturing team ability (scalar) and play style
# (latent embedding). Both men and women have ability + style_0..style_7.

encoder_features = pd.read_csv(f"{EXTERNAL_DIR}/combined_team_encoder_outputs.csv")
enc_cols = [c for c in encoder_features.columns if c not in ("Season", "TeamID")]
encoder_features = encoder_features.rename(columns={c: f"enc_{c}" for c in enc_cols})


# =============================================================================
# Combine all features into one team-level DataFrame
# =============================================================================

# Base roster: all NCAA-seeded teams + all secondary tourney teams
all_teams = pd.concat([
    seed_features[["Season", "TeamID"]],
    secondary_teams[["Season", "TeamID"]],
], ignore_index=True).drop_duplicates()

team_features = all_teams.merge(seed_features, on=["Season", "TeamID"], how="left")
team_features = team_features.merge(season_avgs,  on=["Season", "TeamID"], how="left")
team_features = team_features.merge(opp_change_features, on=["Season", "TeamID"], how="left")
team_features = team_features.merge(win_margin_features,  on=["Season", "TeamID"], how="left")
team_features = team_features.merge(lose_margin_features, on=["Season", "TeamID"], how="left")
team_features = team_features.merge(win_ratio_14d_features, on=["Season", "TeamID"], how="left")
team_features = team_features.merge(sos_win_rate_features, on=["Season", "TeamID"], how="left")
team_features = team_features.merge(elo_features,  on=["Season", "TeamID"], how="left")
team_features = team_features.merge(home_elo_features, on=["Season", "TeamID"], how="left")
team_features = team_features.merge(glm_features,  on=["Season", "TeamID"], how="left")
team_features = team_features.merge(win_quality_features, on=["Season", "TeamID"], how="left")
team_features = team_features.merge(loss_quality_features, on=["Season", "TeamID"], how="left")
team_features = team_features.merge(conf_quality_features, on=["Season", "TeamID"], how="left")
team_features = team_features.merge(exp_features, on=["Season", "TeamID"], how="left")
team_features = team_features.merge(encoder_features, on=["Season", "TeamID"], how="left")

# Fill NaNs for teams missing specific features:
# - avg_lose_margin: NaN for undefeated teams → 0 (no losses)
# - avg_home_elo_gain: NaN for teams with no home games → 0 (neutral)
# - win_ratio_14d: NaN for teams with no late-season games → 0.5 (neutral)
# - sos_win_rate: NaN should not occur, but fill 0.5 as fallback
team_features["avg_lose_margin"] = team_features["avg_lose_margin"].fillna(0)
team_features["avg_home_elo_gain"] = team_features["avg_home_elo_gain"].fillna(0)
team_features["win_ratio_14d"] = team_features["win_ratio_14d"].fillna(0.5)
team_features["sos_win_rate"] = team_features["sos_win_rate"].fillna(0.5)
# win_quality/loss_quality: NaN when team doesn't appear on that side of the
# wins-only GLM (e.g. never lost against relevant teams) → 0 (neutral)
team_features["win_quality"] = team_features["win_quality"].fillna(0)
team_features["loss_quality"] = team_features["loss_quality"].fillna(0)
# mm_exp5: 1 team (1433 in 2021) missing due to 2020 cancellation → 0
team_features["mm_exp5"] = team_features["mm_exp5"].fillna(0)

# Add gender flag derived from TeamID prefix (men's IDs start with "1")
team_features["men_women"] = team_features["TeamID"].apply(
    lambda t: int(str(t).startswith("1"))
)

team_features.to_csv(f"./features/team_features.csv", index=False)

# --- Per-season z-score normalization ---
NORMALIZE_COLS = [c for c in team_features.columns if c.startswith("avg_")]

normalized = team_features.copy()
normalized[NORMALIZE_COLS] = (
    normalized.groupby(["Season", "men_women"])[NORMALIZE_COLS]
    .transform(lambda x: (x - x.mean()) / x.std())
)
normalized.to_csv("./features/team_features_normalized.csv", index=False)
