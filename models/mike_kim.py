"""
Mike Kim's 4th-place NCAA March Madness solution, ported to a standalone script.

Trains leave-one-season-out ensemble on data up to 2024, then predicts and
evaluates on actual 2025 tournament games.

Usage: uv run python models/mike_kim.py
"""

import gc
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import statsmodels.api as sm
import tqdm
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import NuSVC

warnings.filterwarnings("ignore")

DATA_DIR = "data"

BOXCOLS = [
    "T1_Home", "T2_Home",
    "T1_Score", "T1_FGM", "T1_FGA", "T1_FGM3", "T1_FGA3", "T1_FTM", "T1_FTA",
    "T1_OR", "T1_DR", "T1_Ast", "T1_TO", "T1_Stl", "T1_Blk", "T1_PF",
    "T2_Score", "T2_FGM", "T2_FGA", "T2_FGM3", "T2_FGA3", "T2_FTM", "T2_FTA",
    "T2_OR", "T2_DR", "T2_Ast", "T2_TO", "T2_Stl", "T2_Blk", "T2_PF",
    "PointDiff",
]

CAT_FEATURES = [
    "T1_avg_FGM", "T1_avg_FGM3", "T1_avg_FGA3", "T1_avg_FTM", "T1_avg_FTA",
    "T1_avg_OR", "T1_avg_DR", "T1_avg_Ast", "T1_avg_TO", "T1_avg_Stl",
    "T1_avg_opponent_Score", "T1_avg_opponent_FGM", "T1_avg_opponent_FGM3",
    "T1_avg_opponent_FGA3", "T1_avg_opponent_FTM", "T1_avg_opponent_FTA",
    "T1_avg_opponent_OR", "T1_avg_opponent_DR", "T1_avg_opponent_Ast",
    "T1_avg_opponent_TO", "T1_avg_opponent_Stl",
    "T2_avg_FGM", "T2_avg_FGM3", "T2_avg_FGA3", "T2_avg_FTM", "T2_avg_FTA",
    "T2_avg_OR", "T2_avg_DR", "T2_avg_Ast", "T2_avg_TO", "T2_avg_Stl",
    "T2_avg_opponent_Score", "T2_avg_opponent_FGM", "T2_avg_opponent_FGM3",
    "T2_avg_opponent_FGA3", "T2_avg_opponent_FTM", "T2_avg_opponent_FTA",
    "T2_avg_opponent_OR", "T2_avg_opponent_DR", "T2_avg_opponent_Ast",
    "T2_avg_opponent_TO", "T2_avg_opponent_Stl",
]

FEATURES = [
    "men_women",
    "T1_seed", "T2_seed", "Seed_diff",
    "T1_avg_Score", "T1_avg_FGA",
    "T1_awins", "T2_awins",
    "T1_away_wins", "T2_away_wins",
    "laplace_matchup",
    "T1_WinRatio14d", "T2_WinRatio14d",
    "cb_preds1", "cb_preds2",
    "T1_avg_Blk", "T1_avg_PF",
    "T1_avg_opponent_FGA", "T1_avg_opponent_Blk", "T1_avg_opponent_PF",
    "T1_avg_PointDiff",
    "T2_avg_Score", "T2_avg_FGA",
    "T2_avg_Blk", "T2_avg_PF",
    "T2_avg_opponent_FGA", "T2_avg_opponent_Blk", "T2_avg_opponent_PF",
    "T2_avg_PointDiff",
    "T1_elo", "T2_elo", "elo_diff",
    "T1_quality", "T2_quality",
]

XGB_PARAMS = {
    "eval_metric": "mae",
    "eta": 0.02,
    "subsample": 0.35,
    "colsample_bytree": 0.7,
    "num_parallel_tree": 10,
    "min_child_weight": 40,
    "max_depth": 4,
    "gamma": 10,
}


def cauchyobj(preds, dtrain):
    labels = dtrain.get_label()
    c = 5000
    x = preds - labels
    x2 = x**2
    c2 = c**2
    grad = x / (x2 / c2 + 1)
    hess = -c2 * (x2 - c2) / (x2 + c2) ** 2
    return grad, hess


def prepare_data(df):
    """Double the dataset with swapped team positions in box scores."""
    df = df[
        [
            "Season", "DayNum", "LTeamID", "LScore", "WTeamID", "WScore",
            "NumOT", "WHome",
            "LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA",
            "LOR", "LDR", "LAst", "LTO", "LStl", "LBlk", "LPF",
            "WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA",
            "WOR", "WDR", "WAst", "WTO", "WStl", "WBlk", "WPF",
        ]
    ].copy()

    adjot = (40 + 5 * df["NumOT"]) / 40
    adjcols = [
        "LScore", "WScore",
        "LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA",
        "LOR", "LDR", "LAst", "LTO", "LStl", "LBlk", "LPF",
        "WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA",
        "WOR", "WDR", "WAst", "WTO", "WStl", "WBlk", "WPF",
    ]
    for col in adjcols:
        df[col] = df[col] / adjot

    dfswap = df.copy()
    df.columns = [x.replace("W", "T1_").replace("L", "T2_") for x in df.columns]
    dfswap.columns = [x.replace("L", "T1_").replace("W", "T2_") for x in dfswap.columns]
    output = pd.concat([df, dfswap]).reset_index(drop=True)
    output["PointDiff"] = output["T1_Score"] - output["T2_Score"]
    output["win"] = (output["PointDiff"] > 0) * 1
    output["men_women"] = (output["T1_TeamID"].apply(lambda t: str(t).startswith("1"))) * 1
    return output


def compute_win_ratio_14d(regular_data):
    """Win ratio in last 14 days of regular season."""
    regular_data["win14days"] = (
        (regular_data["DayNum"] > 118) & (regular_data["T1_Score"] > regular_data["T2_Score"])
    ).astype(int)
    regular_data["last14days"] = (regular_data["DayNum"] > 118).astype(int)

    ss_new = (
        regular_data.groupby(["Season", "T1_TeamID"])
        .apply(
            lambda x: pd.Series({"WinRatio14d": x["win14days"].sum() / (1 + x["last14days"].sum())}),
            include_groups=False,
        )
        .reset_index()
    )
    ss_new["season_team"] = ss_new["Season"].astype(str) + "_" + ss_new["T1_TeamID"].astype(str)
    return dict(zip(ss_new["season_team"], ss_new["WinRatio14d"]))


def compute_laplace_matchup(regular_data):
    """Head-to-head record with Laplace prior, stored as ratio v[0]/v[1]."""
    s = regular_data["Season"].tolist()
    t1 = regular_data["T1_TeamID"].tolist()
    t2 = regular_data["T2_TeamID"].tolist()
    s1 = regular_data["T1_Score"].tolist()
    s2 = regular_data["T2_Score"].tolist()

    d = defaultdict(lambda: [1, 1])
    for i in range(len(s)):
        tup = f"{s[i]}_{t1[i]}_{t2[i]}"
        if s1[i] > s2[i]:
            d[tup][0] += 1
        else:
            d[tup][1] += 1

    match_dict = defaultdict(lambda: 0.5)
    for k, v in d.items():
        match_dict[k] = v[0] / v[1]
    return match_dict


def compute_away_wins(regular_data):
    """Win/loss record in away games only."""
    l1 = regular_data["T1_TeamID"].tolist()
    l2 = regular_data["T2_TeamID"].tolist()
    s0 = regular_data["Season"].tolist()
    s1 = regular_data["T1_Score"].tolist()
    s2 = regular_data["T2_Score"].tolist()
    h1 = regular_data["T1_Home"].tolist()
    h2 = regular_data["T2_Home"].tolist()

    home_dict = defaultdict(lambda: [0, 0])
    for i in range(len(l1)):
        k = f"{s0[i]}_{l1[i]}"
        if s1[i] > s2[i] and h1[i] == -1:
            home_dict[k][0] += 1
        elif s1[i] < s2[i] and h1[i] == -1:
            home_dict[k][1] += 1

    for i in range(len(l2)):
        k = f"{s0[i]}_{l2[i]}"
        if s1[i] < s2[i] and h2[i] == -1:
            home_dict[k][0] += 1
        elif s1[i] > s2[i] and h2[i] == -1:
            home_dict[k][1] += 1

    away_dict = {}
    for k, v in home_dict.items():
        away_dict[k] = v[0] / (v[0] + v[1])
    return away_dict


def compute_sos_adjusted_wins(regular_data):
    """SOS-adjusted win rate (two-pass)."""
    l1 = regular_data["T1_TeamID"].tolist()
    l2 = regular_data["T2_TeamID"].tolist()
    s0 = regular_data["Season"].tolist()
    s1 = regular_data["T1_Score"].tolist()
    s2 = regular_data["T2_Score"].tolist()

    # Pass 1: raw win rate
    l_dict = defaultdict(list)
    for i in range(len(l1)):
        k = f"{s0[i]}_{l1[i]}"
        l_dict[k].append(1 if s1[i] > s2[i] else 0)
    for i in range(len(l2)):
        k = f"{s0[i]}_{l2[i]}"
        l_dict[k].append(1 if s1[i] < s2[i] else 0)

    awins_dict = defaultdict(lambda: np.nan)
    for k, v in l_dict.items():
        awins_dict[k] = np.mean(v)

    # Pass 2: credit opponent's win rate for wins, 0 for losses
    l_dict = defaultdict(list)
    for i in range(len(l1)):
        k = f"{s0[i]}_{l1[i]}"
        if s1[i] < s2[i]:
            l_dict[k].append(0)
        else:
            l_dict[k].append(awins_dict[f"{s0[i]}_{l2[i]}"])
    for i in range(len(l2)):
        k = f"{s0[i]}_{l2[i]}"
        if s1[i] > s2[i]:
            l_dict[k].append(0)
        else:
            l_dict[k].append(awins_dict[f"{s0[i]}_{l1[i]}"])

    awins_dict2 = defaultdict(lambda: np.nan)
    for k, v in l_dict.items():
        awins_dict2[k] = np.mean(v)
    return awins_dict2


def compute_elo(regular_data, seeds):
    """End-of-regular-season Elo ratings, reset each season."""
    base_elo = 1000
    elo_width = 400
    k_factor = 100

    def expected_result(elo_a, elo_b):
        return 1.0 / (1 + 10 ** ((elo_b - elo_a) / elo_width))

    def update_elo(winner_elo, loser_elo):
        expected_win = expected_result(winner_elo, loser_elo)
        change_in_elo = k_factor * (1 - expected_win)
        return winner_elo + change_in_elo, loser_elo - change_in_elo

    elos = []
    for season in sorted(set(seeds["Season"])):
        ss = regular_data.loc[regular_data["Season"] == season]
        ss = ss.loc[ss["win"] == 1].reset_index(drop=True)
        teams = set(ss["T1_TeamID"]) | set(ss["T2_TeamID"])
        elo = dict(zip(teams, [base_elo] * len(teams)))
        for i in range(ss.shape[0]):
            w_team, l_team = ss.loc[i, "T1_TeamID"], ss.loc[i, "T2_TeamID"]
            w_elo_new, l_elo_new = update_elo(elo[w_team], elo[l_team])
            elo[w_team] = w_elo_new
            elo[l_team] = l_elo_new
        elo_df = pd.DataFrame.from_dict(elo, orient="index").reset_index()
        elo_df = elo_df.rename({"index": "TeamID", 0: "elo"}, axis=1)
        elo_df["Season"] = season
        elos.append(elo_df)
    return pd.concat(elos)


def compute_glm_quality(regular_data, seeds):
    """GLM quality: team strength from PointDiff ~ -1 + T1_TeamID + T2_TeamID."""
    regular_data = regular_data.copy()
    regular_data["ST1"] = (
        regular_data["Season"].astype(int).astype(str) + "/" + regular_data["T1_TeamID"].astype(int).astype(str)
    )
    regular_data["ST2"] = (
        regular_data["Season"].astype(int).astype(str) + "/" + regular_data["T2_TeamID"].astype(int).astype(str)
    )

    seeds_st1 = seeds[["Season", "TeamID"]].copy()
    seeds_st1["ST1"] = seeds_st1["Season"].astype(str) + "/" + seeds_st1["TeamID"].astype(str)
    seeds_st2 = seeds[["Season", "TeamID"]].copy()
    seeds_st2["ST2"] = seeds_st2["Season"].astype(str) + "/" + seeds_st2["TeamID"].astype(str)

    st = set(seeds_st1["ST1"]) | set(seeds_st2["ST2"])
    st = st | set(
        regular_data.loc[
            (regular_data["T1_Score"] > regular_data["T2_Score"]) & (regular_data["ST2"].isin(st)),
            "ST1",
        ]
    )

    dt = regular_data.loc[regular_data["ST1"].isin(st) | regular_data["ST2"].isin(st)].copy()
    dt["T1_TeamID"] = dt["T1_TeamID"].astype(str)
    dt["T2_TeamID"] = dt["T2_TeamID"].astype(str)
    dt.loc[~dt["ST1"].isin(st), "T1_TeamID"] = "0000"
    dt.loc[~dt["ST2"].isin(st), "T2_TeamID"] = "0000"

    def team_quality(season, men_women):
        formula = "PointDiff~-1+T1_TeamID+T2_TeamID"
        glm = sm.GLM.from_formula(
            formula=formula,
            data=dt.loc[(dt["Season"] == season) & (dt["men_women"] == men_women)],
            family=sm.families.Gaussian(),
        ).fit()
        quality = pd.DataFrame(glm.params).reset_index()
        quality.columns = ["TeamID", "quality"]
        quality["Season"] = season
        quality = quality.loc[quality.TeamID.str.contains("T1_")].reset_index(drop=True)
        quality["TeamID"] = quality["TeamID"].apply(lambda x: x[10:14]).astype(int)
        return quality

    glm_quality = []
    seasons = sorted(set(seeds["Season"]))
    for s in tqdm.tqdm(seasons, unit="season", desc="GLM quality"):
        if s >= 2010:
            glm_quality.append(team_quality(s, 0))
        if s >= 2003:
            glm_quality.append(team_quality(s, 1))

    return pd.concat(glm_quality).reset_index(drop=True)


def compute_cross_gender_preds(tourney_data):
    """Train NuSVC + KNN on one gender, predict other."""
    np.random.seed(0)

    # Men -> predict women
    cb_model1a = make_pipeline(StandardScaler(), NuSVC(probability=True, nu=0.6, kernel="poly", gamma="scale", degree=2))
    cb_model1b = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=100, weights="uniform", p=2, metric="minkowski"))

    x_train = tourney_data.loc[tourney_data["men_women"] == 1, CAT_FEATURES].values
    y_train = tourney_data.loc[tourney_data["men_women"] == 1, "PointDiff"].values
    cb_model1a.fit(x_train, (y_train > 0) * 1.0)
    cb_model1b.fit(x_train, y_train)

    x_test = tourney_data.loc[tourney_data["men_women"] != 1, CAT_FEATURES].values
    preds1a = cb_model1a.predict_proba(x_test)[:, 1]
    preds1b = cb_model1b.predict(x_test)

    # Women -> predict men
    cb_model2a = make_pipeline(StandardScaler(), NuSVC(probability=True, nu=0.6, kernel="poly", gamma="scale", degree=2))
    cb_model2b = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=100, weights="uniform", p=2, metric="minkowski"))

    x_train = tourney_data.loc[tourney_data["men_women"] != 1, CAT_FEATURES].values
    y_train = tourney_data.loc[tourney_data["men_women"] != 1, "PointDiff"].values
    cb_model2a.fit(x_train, (y_train > 0) * 1.0)
    cb_model2b.fit(x_train, y_train)

    x_test = tourney_data.loc[tourney_data["men_women"] == 1, CAT_FEATURES].values
    preds2a = cb_model2a.predict_proba(x_test)[:, 1]
    preds2b = cb_model2b.predict(x_test)

    # Assign: men get women-trained preds and vice versa
    tourney_data["cb_preds1"] = np.nan
    tourney_data.loc[tourney_data["men_women"] == 1, "cb_preds1"] = preds2a
    tourney_data.loc[tourney_data["men_women"] != 1, "cb_preds1"] = preds1a

    tourney_data["cb_preds2"] = np.nan
    tourney_data.loc[tourney_data["men_women"] == 1, "cb_preds2"] = preds2b
    tourney_data.loc[tourney_data["men_women"] != 1, "cb_preds2"] = preds1b

    return tourney_data, cb_model1a, cb_model1b, cb_model2a, cb_model2b


def make_strings(x):
    """Convert leaf indices to string representation for TF-IDF."""
    output_list = []
    for i in range(x.shape[0]):
        tmp_str = ""
        for j in range(x.shape[1]):
            tmp_str += str(j) + "_" + str(int(x[i][j])) + " "
        output_list.append(tmp_str)
    return output_list


def build_features(regular_results, tourney_results, seeds, max_regular_season, max_tourney_season):
    """Build all features for tourney_data. Returns tourney_data + intermediate dicts for 2025 prediction."""

    # Filter seasons
    regular_results = regular_results.loc[
        (regular_results["Season"] >= 2003) & (regular_results["Season"] <= max_regular_season)
    ].copy()
    tourney_results = tourney_results.loc[
        (tourney_results["Season"] >= 2003) & (tourney_results["Season"] <= max_tourney_season)
    ].copy()
    seeds = seeds.loc[
        (seeds["Season"] >= 2003) & (seeds["Season"] <= max_regular_season)
    ].copy()

    # Add WHome
    wloc = {"H": 1, "A": -1, "N": np.nan}
    regular_results["WHome"] = regular_results["WLoc"].map(lambda x: wloc[x])
    tourney_results["WHome"] = tourney_results["WLoc"].map(lambda x: wloc[x])

    # Prepare data (double + normalize)
    regular_data = prepare_data(regular_results)
    tourney_data = prepare_data(tourney_results)

    # Seeds
    seeds["seed"] = seeds["Seed"].apply(lambda x: int(x[1:3]))
    seeds_T1 = seeds[["Season", "TeamID", "seed"]].copy()
    seeds_T2 = seeds[["Season", "TeamID", "seed"]].copy()
    seeds_T1.columns = ["Season", "T1_TeamID", "T1_seed"]
    seeds_T2.columns = ["Season", "T2_TeamID", "T2_seed"]

    tourney_data = tourney_data[["Season", "T1_TeamID", "T2_TeamID", "PointDiff", "win", "men_women"]]
    tourney_data = pd.merge(tourney_data, seeds_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, seeds_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["Seed_diff"] = tourney_data["T2_seed"] - tourney_data["T1_seed"]

    # Win ratio last 14 days
    ratio_dict = compute_win_ratio_14d(regular_data)

    # Laplace matchup
    match_dict = compute_laplace_matchup(regular_data)

    # Away wins
    away_dict = compute_away_wins(regular_data)

    # SOS-adjusted wins
    awins_dict = compute_sos_adjusted_wins(regular_data)

    # Season averages + join features
    ss = regular_data.groupby(["Season", "T1_TeamID"])[BOXCOLS].agg("mean").reset_index()

    ss_T1 = ss.copy()
    ss_T1.columns = [
        "T1_avg_" + x.replace("T1_", "").replace("T2_", "opponent_") for x in ss_T1.columns
    ]
    ss_T1 = ss_T1.rename({"T1_avg_Season": "Season", "T1_avg_TeamID": "T1_TeamID"}, axis=1)
    ss_T1["T1_WinRatio14d"] = ss_T1["Season"].astype(str) + "_" + ss_T1["T1_TeamID"].astype(str)
    ss_T1["T1_away_wins"] = ss_T1["T1_WinRatio14d"].map(away_dict)
    ss_T1["T1_awins"] = ss_T1["T1_WinRatio14d"].map(awins_dict)
    ss_T1["T1_WinRatio14d"] = ss_T1["T1_WinRatio14d"].map(ratio_dict)

    ss_T2 = ss.copy()
    ss_T2.columns = [
        "T2_avg_" + x.replace("T1_", "").replace("T2_", "opponent_") for x in ss_T2.columns
    ]
    ss_T2 = ss_T2.rename({"T2_avg_Season": "Season", "T2_avg_TeamID": "T2_TeamID"}, axis=1)
    ss_T2["T2_WinRatio14d"] = ss_T2["Season"].astype(str) + "_" + ss_T2["T2_TeamID"].astype(str)
    ss_T2["T2_away_wins"] = ss_T2["T2_WinRatio14d"].map(away_dict)
    ss_T2["T2_awins"] = ss_T2["T2_WinRatio14d"].map(awins_dict)
    ss_T2["T2_WinRatio14d"] = ss_T2["T2_WinRatio14d"].map(ratio_dict)

    tourney_data = pd.merge(tourney_data, ss_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, ss_T2, on=["Season", "T2_TeamID"], how="left")

    tourney_data["laplace_matchup"] = (
        tourney_data["Season"].astype(str)
        + "_"
        + tourney_data["T1_TeamID"].astype(str)
        + "_"
        + tourney_data["T2_TeamID"].astype(str)
    ).map(match_dict)

    # Elo
    elos = compute_elo(regular_data, seeds)
    elos_T1 = elos.copy().rename({"TeamID": "T1_TeamID", "elo": "T1_elo"}, axis=1)
    elos_T2 = elos.copy().rename({"TeamID": "T2_TeamID", "elo": "T2_elo"}, axis=1)
    tourney_data = pd.merge(tourney_data, elos_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, elos_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["elo_diff"] = tourney_data["T1_elo"] - tourney_data["T2_elo"]

    # GLM quality
    glm_quality = compute_glm_quality(regular_data, seeds)
    glm_quality_T1 = glm_quality.copy()
    glm_quality_T2 = glm_quality.copy()
    glm_quality_T1.columns = ["T1_TeamID", "T1_quality", "Season"]
    glm_quality_T2.columns = ["T2_TeamID", "T2_quality", "Season"]
    tourney_data = pd.merge(tourney_data, glm_quality_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, glm_quality_T2, on=["Season", "T2_TeamID"], how="left")

    # Cross-gender predictions
    tourney_data, cb1a, cb1b, cb2a, cb2b = compute_cross_gender_preds(tourney_data)

    # Return everything needed to build 2025 test features
    context = {
        "seeds_T1": seeds_T1,
        "seeds_T2": seeds_T2,
        "ss_T1": ss_T1,
        "ss_T2": ss_T2,
        "elos_T1": elos_T1,
        "elos_T2": elos_T2,
        "glm_quality_T1": glm_quality_T1,
        "glm_quality_T2": glm_quality_T2,
        "match_dict": match_dict,
        "cb_model1a": cb1a,
        "cb_model1b": cb1b,
        "cb_model2a": cb2a,
        "cb_model2b": cb2b,
    }
    return tourney_data, context


def build_2025_test(tourney_results_2025, context):
    """Build feature matrix for actual 2025 tournament games using the context from training."""
    seeds_T1 = context["seeds_T1"]
    seeds_T2 = context["seeds_T2"]
    ss_T1 = context["ss_T1"]
    ss_T2 = context["ss_T2"]
    elos_T1 = context["elos_T1"]
    elos_T2 = context["elos_T2"]
    glm_quality_T1 = context["glm_quality_T1"]
    glm_quality_T2 = context["glm_quality_T2"]
    match_dict = context["match_dict"]
    cb1a = context["cb_model1a"]
    cb1b = context["cb_model1b"]
    cb2a = context["cb_model2a"]
    cb2b = context["cb_model2b"]

    # Add WHome and prepare
    wloc = {"H": 1, "A": -1, "N": np.nan}
    tourney_results_2025 = tourney_results_2025.copy()
    tourney_results_2025["WHome"] = tourney_results_2025["WLoc"].map(lambda x: wloc[x])
    test_data = prepare_data(tourney_results_2025)

    # Keep only T1 < T2 rows (canonical ordering, like submission format)
    test_data = test_data.loc[test_data["T1_TeamID"] < test_data["T2_TeamID"]].reset_index(drop=True)

    test_data = test_data[["Season", "T1_TeamID", "T2_TeamID", "PointDiff", "win", "men_women"]]

    # Seeds
    test_data = pd.merge(test_data, seeds_T1, on=["Season", "T1_TeamID"], how="left")
    test_data = pd.merge(test_data, seeds_T2, on=["Season", "T2_TeamID"], how="left")
    test_data["Seed_diff"] = test_data["T2_seed"] - test_data["T1_seed"]

    # Season averages
    test_data = pd.merge(test_data, ss_T1, on=["Season", "T1_TeamID"], how="left")
    test_data = pd.merge(test_data, ss_T2, on=["Season", "T2_TeamID"], how="left")

    # Laplace matchup
    test_data["laplace_matchup"] = (
        test_data["Season"].astype(str)
        + "_"
        + test_data["T1_TeamID"].astype(str)
        + "_"
        + test_data["T2_TeamID"].astype(str)
    ).map(match_dict)

    # Elo
    test_data = pd.merge(test_data, elos_T1, on=["Season", "T1_TeamID"], how="left")
    test_data = pd.merge(test_data, elos_T2, on=["Season", "T2_TeamID"], how="left")
    test_data["elo_diff"] = test_data["T1_elo"] - test_data["T2_elo"]

    # GLM quality
    test_data = pd.merge(test_data, glm_quality_T1, on=["Season", "T1_TeamID"], how="left")
    test_data = pd.merge(test_data, glm_quality_T2, on=["Season", "T2_TeamID"], how="left")

    # Cross-gender predictions
    # Men get women-trained preds and vice versa
    test_data["cb_preds1"] = np.nan
    test_data["cb_preds2"] = np.nan

    men_mask = test_data["men_women"] == 1
    women_mask = test_data["men_women"] != 1

    if women_mask.any():
        x_w = test_data.loc[women_mask, CAT_FEATURES].values
        test_data.loc[women_mask, "cb_preds1"] = cb1a.predict_proba(x_w)[:, 1]
        test_data.loc[women_mask, "cb_preds2"] = cb1b.predict(x_w)

    if men_mask.any():
        x_m = test_data.loc[men_mask, CAT_FEATURES].values
        test_data.loc[men_mask, "cb_preds1"] = cb2a.predict_proba(x_m)[:, 1]
        test_data.loc[men_mask, "cb_preds2"] = cb2b.predict(x_m)

    return test_data


def run_pipeline():
    """Train LOSO ensemble on <=2024, predict and evaluate on 2025."""
    print("Loading data...")
    M_regular = pd.read_csv(f"{DATA_DIR}/MRegularSeasonDetailedResults.csv")
    M_tourney = pd.read_csv(f"{DATA_DIR}/MNCAATourneyDetailedResults.csv")
    M_seeds = pd.read_csv(f"{DATA_DIR}/MNCAATourneySeeds.csv")
    W_regular = pd.read_csv(f"{DATA_DIR}/WRegularSeasonDetailedResults.csv")
    W_tourney = pd.read_csv(f"{DATA_DIR}/WNCAATourneyDetailedResults.csv")
    W_seeds = pd.read_csv(f"{DATA_DIR}/WNCAATourneySeeds.csv")

    regular_results = pd.concat([M_regular, W_regular])
    tourney_results = pd.concat([M_tourney, W_tourney])
    seeds = pd.concat([M_seeds, W_seeds])

    # ----- Build training features (regular <=2025, tourney <=2024) -----
    print("\n=== Building training features (tourney <=2024) ===")
    tourney_data, context = build_features(
        regular_results, tourney_results, seeds,
        max_regular_season=2025, max_tourney_season=2024,
    )
    print(f"Training tourney data shape: {tourney_data.shape}")

    # ----- Train LOSO XGBoost models + logistic calibrators -----
    print("\n=== Training leave-one-season-out XGBoost ensemble ===")
    models = {}
    calibrators = {}

    # # --- CV evaluation (commented out) ---
    # oof_mae = []
    # brier_list = []
    # for oof_season in sorted(set(tourney_data.Season)):
    #     x_train = tourney_data.loc[tourney_data["Season"] != oof_season, FEATURES].values
    #     y_train = tourney_data.loc[tourney_data["Season"] != oof_season, "PointDiff"].values
    #     x_val = tourney_data.loc[tourney_data["Season"] == oof_season, FEATURES].values
    #     y_val = tourney_data.loc[tourney_data["Season"] == oof_season, "PointDiff"].values
    #
    #     dtrain = xgb.DMatrix(x_train, label=y_train)
    #     dval = xgb.DMatrix(x_val, label=y_val)
    #
    #     models[oof_season] = xgb.train(
    #         params=XGB_PARAMS, dtrain=dtrain, num_boost_round=400, obj=cauchyobj,
    #     )
    #     preds = models[oof_season].predict(dval)
    #     mae = mean_absolute_error(y_val, preds)
    #     print(f"  Season {oof_season} MAE: {mae:.4f}")
    #     oof_mae.append(mae)
    #
    #     # Logistic calibration
    #     gc.collect()
    #     tmp = models[oof_season].predict(dtrain, pred_leaf=True)
    #     tmp = make_strings(tmp)
    #     calibrater = make_pipeline(
    #         TfidfVectorizer(),
    #         LogisticRegression(solver="liblinear", random_state=0, max_iter=300),
    #     )
    #     calibrater.fit(tmp, (y_train > 0) * 1)
    #     calibrators[oof_season] = calibrater
    #
    #     tmp = models[oof_season].predict(dval, pred_leaf=True)
    #     tmp = make_strings(tmp)
    #     preds_prob = calibrater.predict_proba(tmp)[:, 1]
    #     bscore = brier_score_loss((y_val > 0) * 1, preds_prob)
    #     brier_list.append(bscore)
    #     print(f"  Season {oof_season} Brier: {bscore:.4f}")
    #
    # print(f"\n  Average MAE: {np.mean(oof_mae):.4f}")
    # print(f"  Average Brier: {np.mean(brier_list):.4f}")

    for oof_season in sorted(set(tourney_data.Season)):
        gc.collect()
        x_train = tourney_data.loc[tourney_data["Season"] != oof_season, FEATURES].values
        y_train = tourney_data.loc[tourney_data["Season"] != oof_season, "PointDiff"].values

        dtrain = xgb.DMatrix(x_train, label=y_train)

        models[oof_season] = xgb.train(
            params=XGB_PARAMS, dtrain=dtrain, num_boost_round=400, obj=cauchyobj,
        )

        # Logistic calibration on leaf indices
        tmp = models[oof_season].predict(dtrain, pred_leaf=True)
        tmp = make_strings(tmp)
        calibrater = make_pipeline(
            TfidfVectorizer(),
            LogisticRegression(solver="liblinear", random_state=0, max_iter=300),
        )
        calibrater.fit(tmp, (y_train > 0) * 1)
        calibrators[oof_season] = calibrater
        print(f"  Trained model for held-out season {oof_season}")

    print(f"\n  Total ensemble models: {len(models)}")

    # ----- Build 2025 test set from actual tournament games -----
    print("\n=== Building 2025 test set from actual tournament games ===")
    tourney_2025 = tourney_results.loc[tourney_results["Season"] == 2025].copy()
    print(f"  2025 tournament games: {len(tourney_2025)}")

    test_data = build_2025_test(tourney_2025, context)
    print(f"  Test data shape (canonical pairs): {test_data.shape}")

    # ----- Ensemble prediction: average across all LOSO models -----
    print("\n=== Ensemble prediction on 2025 ===")
    all_preds = []
    all_margin_preds = []
    dtest = xgb.DMatrix(test_data[FEATURES].values)

    for oof_season in sorted(models.keys()):
        # Margin predictions
        margin_pred = models[oof_season].predict(dtest)
        all_margin_preds.append(margin_pred)

        # Probability predictions via leaf calibration
        leaf_preds = models[oof_season].predict(dtest, pred_leaf=True)
        leaf_strings = make_strings(leaf_preds)
        prob_preds = calibrators[oof_season].predict_proba(leaf_strings)[:, 1]
        all_preds.append(prob_preds)

    ensemble_probs = np.array(all_preds).mean(axis=0)
    ensemble_margins = np.array(all_margin_preds).mean(axis=0)

    # ----- Evaluate -----
    y_true_binary = (test_data["PointDiff"].values > 0).astype(int)
    y_true_margin = test_data["PointDiff"].values

    brier = brier_score_loss(y_true_binary, ensemble_probs)
    logloss = log_loss(y_true_binary, ensemble_probs)
    mae = mean_absolute_error(y_true_margin, ensemble_margins)
    accuracy = np.mean((ensemble_probs > 0.5) == y_true_binary)

    print(f"\n{'='*50}")
    print(f"  2025 Tournament Evaluation ({len(test_data)} games)")
    print(f"{'='*50}")
    print(f"  Brier Score:  {brier:.4f}")
    print(f"  Log Loss:     {logloss:.4f}")
    print(f"  MAE (margin): {mae:.4f}")
    print(f"  Accuracy:     {accuracy:.4f} ({int(accuracy * len(test_data))}/{len(test_data)})")

    # Per-gender breakdown
    for gender, label in [(1, "Men"), (0, "Women")]:
        mask = test_data["men_women"].values == gender
        if mask.sum() == 0:
            continue
        b = brier_score_loss(y_true_binary[mask], ensemble_probs[mask])
        ll = log_loss(y_true_binary[mask], ensemble_probs[mask])
        m = mean_absolute_error(y_true_margin[mask], ensemble_margins[mask])
        acc = np.mean((ensemble_probs[mask] > 0.5) == y_true_binary[mask])
        n = mask.sum()
        print(f"\n  {label} ({n} games):")
        print(f"    Brier: {b:.4f}  LogLoss: {ll:.4f}  MAE: {m:.4f}  Acc: {acc:.4f}")

    # Show some example predictions
    print(f"\n{'='*50}")
    print("  Sample predictions (first 10 games)")
    print(f"{'='*50}")
    for i in range(min(10, len(test_data))):
        row = test_data.iloc[i]
        t1, t2 = int(row["T1_TeamID"]), int(row["T2_TeamID"])
        actual = "T1 wins" if row["PointDiff"] > 0 else "T2 wins"
        prob = ensemble_probs[i]
        predicted = "T1 wins" if prob > 0.5 else "T2 wins"
        correct = "ok" if (prob > 0.5) == (row["PointDiff"] > 0) else "WRONG"
        print(f"  {t1} vs {t2}: P(T1)={prob:.3f} | {predicted} | actual: {actual} ({row['PointDiff']:+.0f}) [{correct}]")

    # ----- Write submission CSV -----
    submission = pd.DataFrame({
        "ID": (
            test_data["Season"].astype(int).astype(str)
            + "_"
            + test_data["T1_TeamID"].astype(int).astype(str)
            + "_"
            + test_data["T2_TeamID"].astype(int).astype(str)
        ),
        "Pred": ensemble_probs,
    })
    out_path = "models/mike_kim_2025_submission.csv"
    submission.to_csv(out_path, index=False)
    print(f"\n  Submission saved to {out_path} ({len(submission)} rows)")


if __name__ == "__main__":
    run_pipeline()
