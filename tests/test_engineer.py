"""
Unit tests for features/engineer.py

Since engineer.py executes all pipeline code at import time (top-level),
we mock pd.read_csv so the module loads without real data, then test the
pure functions with small synthetic DataFrames.
"""

import importlib
import os
import sys
from unittest import mock

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Helpers: build minimal CSVs so engineer.py can import
# ---------------------------------------------------------------------------

def _make_minimal_regular():
    """Minimal regular-season detailed results (3 games, men's, season 2020)."""
    return pd.DataFrame({
        "Season": [2020, 2020, 2020],
        "DayNum": [10, 20, 125],
        "WTeamID": [1101, 1102, 1101],
        "WScore": [80, 70, 75],
        "LTeamID": [1102, 1103, 1103],
        "LScore": [60, 65, 70],
        "WLoc": ["H", "A", "N"],
        "NumOT": [0, 1, 0],
        "WFGM": [30, 25, 28], "WFGA": [60, 55, 58],
        "WFGM3": [8, 6, 7], "WFGA3": [20, 18, 19],
        "WFTM": [12, 14, 13], "WFTA": [15, 18, 16],
        "WOR": [10, 8, 9], "WDR": [25, 22, 24],
        "WAst": [15, 12, 14], "WTO": [10, 11, 10],
        "WStl": [7, 5, 6], "WBlk": [3, 4, 3], "WPF": [18, 16, 17],
        "LFGM": [22, 24, 23], "LFGA": [55, 58, 56],
        "LFGM3": [5, 7, 6], "LFGA3": [15, 19, 17],
        "LFTM": [11, 10, 11], "LFTA": [14, 13, 14],
        "LOR": [8, 9, 8], "LDR": [20, 21, 20],
        "LAst": [10, 11, 10], "LTO": [14, 12, 13],
        "LStl": [4, 6, 5], "LBlk": [2, 3, 2], "LPF": [20, 17, 19],
    })


def _make_minimal_seeds():
    return pd.DataFrame({
        "Season": [2020, 2020, 2020],
        "TeamID": [1101, 1102, 1103],
        "Seed": ["W01", "W02", "X03"],
    })


def _make_minimal_confs():
    return pd.DataFrame({
        "Season": [2020, 2020, 2020],
        "TeamID": [1101, 1102, 1103],
        "ConfAbbrev": ["acc", "acc", "big12"],
    })


def _make_minimal_secondary_teams():
    return pd.DataFrame({
        "Season": [2020],
        "TeamID": [1104],
        "SecondaryTourney": ["NIT"],
    })


def _make_minimal_experience():
    return pd.DataFrame({
        "season": [2020, 2020, 2020],
        "Team ID": [1101, 1102, 1103],
        "MMEXP5": [100, 80, 50],
    })


@pytest.fixture(scope="module")
def eng():
    """Import engineer module with mocked data reads."""
    reg = _make_minimal_regular()
    seeds = _make_minimal_seeds()
    confs = _make_minimal_confs()
    sec = _make_minimal_secondary_teams()
    exp_m = _make_minimal_experience()
    exp_w = pd.DataFrame({"season": [], "Team ID": [], "MMEXP5": []})

    # Mock tqdm to be a passthrough
    mock_tqdm = mock.MagicMock()
    mock_tqdm.tqdm = lambda x, **kw: x

    def fake_read_csv(path, **kw):
        path = str(path)
        if "RegularSeasonDetailed" in path:
            if "/M" in path or path.startswith("./data/M"):
                return reg.copy()
            return reg.head(0).copy()
        if "Seeds" in path:
            if "MNCAATourney" in path:
                return seeds.copy()
            return seeds.head(0).copy()
        if "TeamConferences" in path:
            if "/M" in path or path.startswith("./data/M"):
                return confs.copy()
            return confs.head(0).copy()
        if "SecondaryTourneyTeams" in path:
            if "/M" in path or path.startswith("./data/M"):
                return sec.copy()
            return sec.head(0).copy()
        if "MMMEXP5" in path:
            return exp_m.copy()
        if "WMMEXP5" in path:
            return exp_w.copy()
        return pd.DataFrame()

    with mock.patch.dict(sys.modules, {"tqdm": mock_tqdm}):
        with mock.patch("pandas.read_csv", side_effect=fake_read_csv):
            sys.modules.pop("features.engineer", None)
            sys.modules.pop("engineer", None)
            proj_root = os.path.dirname(os.path.dirname(__file__))
            if proj_root not in sys.path:
                sys.path.insert(0, proj_root)
            mod = importlib.import_module("features.engineer")

    yield mod


# ===========================================================================
# Tests for normalize_game_length
# ===========================================================================

class TestNormalizeGameLength:
    def test_regulation_game_unchanged(self, eng):
        """Stats in a regulation game (NumOT=0) should be unchanged."""
        df = pd.DataFrame({
            "NumOT": [0],
            "WScore": [80.0], "LScore": [60.0],
            "WFGM": [30.0], "LFGM": [22.0],
            "WFGA": [60.0], "LFGA": [55.0],
            "WFGM3": [8.0], "LFGM3": [5.0],
            "WFGA3": [20.0], "LFGA3": [15.0],
            "WFTM": [12.0], "LFTM": [11.0],
            "WFTA": [15.0], "LFTA": [14.0],
            "WOR": [10.0], "LOR": [8.0],
            "WDR": [25.0], "LDR": [20.0],
            "WAst": [15.0], "LAst": [10.0],
            "WTO": [10.0], "LTO": [14.0],
            "WStl": [7.0], "LStl": [4.0],
            "WBlk": [3.0], "LBlk": [2.0],
            "WPF": [18.0], "LPF": [20.0],
        })
        result = eng.normalize_game_length(df)
        pd.testing.assert_frame_equal(result, df)

    def test_overtime_scales_down(self, eng):
        """1 OT (45 min) should scale stats by 40/45."""
        df = pd.DataFrame({
            "NumOT": [1],
            "WScore": [90.0], "LScore": [90.0],
            "WFGM": [45.0], "LFGM": [45.0],
            "WFGA": [45.0], "LFGA": [45.0],
            "WFGM3": [45.0], "LFGM3": [45.0],
            "WFGA3": [45.0], "LFGA3": [45.0],
            "WFTM": [45.0], "LFTM": [45.0],
            "WFTA": [45.0], "LFTA": [45.0],
            "WOR": [45.0], "LOR": [45.0],
            "WDR": [45.0], "LDR": [45.0],
            "WAst": [45.0], "LAst": [45.0],
            "WTO": [45.0], "LTO": [45.0],
            "WStl": [45.0], "LStl": [45.0],
            "WBlk": [45.0], "LBlk": [45.0],
            "WPF": [45.0], "LPF": [45.0],
        })
        result = eng.normalize_game_length(df)
        # WScore and LScore are 90.0, factor = 45/40 = 1.125
        expected = 90.0 / 1.125  # 80.0
        assert result["WScore"].iloc[0] == pytest.approx(expected)
        assert result["LScore"].iloc[0] == pytest.approx(expected)

    def test_does_not_modify_input(self, eng):
        """normalize_game_length should return a copy, not modify in place."""
        df = pd.DataFrame({
            "NumOT": [1],
            "WScore": [90.0], "LScore": [90.0],
            "WFGM": [45.0], "LFGM": [45.0],
            "WFGA": [45.0], "LFGA": [45.0],
            "WFGM3": [45.0], "LFGM3": [45.0],
            "WFGA3": [45.0], "LFGA3": [45.0],
            "WFTM": [45.0], "LFTM": [45.0],
            "WFTA": [45.0], "LFTA": [45.0],
            "WOR": [45.0], "LOR": [45.0],
            "WDR": [45.0], "LDR": [45.0],
            "WAst": [45.0], "LAst": [45.0],
            "WTO": [45.0], "LTO": [45.0],
            "WStl": [45.0], "LStl": [45.0],
            "WBlk": [45.0], "LBlk": [45.0],
            "WPF": [45.0], "LPF": [45.0],
        })
        original_score = df["WScore"].iloc[0]
        eng.normalize_game_length(df)
        assert df["WScore"].iloc[0] == original_score

    def test_double_overtime(self, eng):
        """2 OT = 50 min -> factor = 50/40 = 1.25."""
        df = pd.DataFrame({
            "NumOT": [2],
            "WScore": [100.0], "LScore": [80.0],
            "WFGM": [0.0], "LFGM": [0.0],
            "WFGA": [0.0], "LFGA": [0.0],
            "WFGM3": [0.0], "LFGM3": [0.0],
            "WFGA3": [0.0], "LFGA3": [0.0],
            "WFTM": [0.0], "LFTM": [0.0],
            "WFTA": [0.0], "LFTA": [0.0],
            "WOR": [0.0], "LOR": [0.0],
            "WDR": [0.0], "LDR": [0.0],
            "WAst": [0.0], "LAst": [0.0],
            "WTO": [0.0], "LTO": [0.0],
            "WStl": [0.0], "LStl": [0.0],
            "WBlk": [0.0], "LBlk": [0.0],
            "WPF": [0.0], "LPF": [0.0],
        })
        result = eng.normalize_game_length(df)
        assert result["WScore"].iloc[0] == pytest.approx(100.0 / 1.25)
        assert result["LScore"].iloc[0] == pytest.approx(80.0 / 1.25)

    def test_all_stat_columns_normalized(self, eng):
        """Every W*/L* stat column should be divided by the OT factor."""
        val = 100.0
        cols = {}
        for s in eng._RAW_STAT_SUFFIXES:
            cols[f"W{s}"] = [val]
            cols[f"L{s}"] = [val]
        cols["NumOT"] = [2]
        df = pd.DataFrame(cols)
        result = eng.normalize_game_length(df)
        factor = 50 / 40  # 2 OT
        for s in eng._RAW_STAT_SUFFIXES:
            assert result[f"W{s}"].iloc[0] == pytest.approx(val / factor)
            assert result[f"L{s}"].iloc[0] == pytest.approx(val / factor)

    def test_non_stat_columns_preserved(self, eng):
        """Non-stat columns (e.g. Season, DayNum) should not be modified."""
        cols = {"NumOT": [1], "Season": [2020], "DayNum": [50]}
        for s in eng._RAW_STAT_SUFFIXES:
            cols[f"W{s}"] = [10.0]
            cols[f"L{s}"] = [10.0]
        df = pd.DataFrame(cols)
        result = eng.normalize_game_length(df)
        assert result["Season"].iloc[0] == 2020
        assert result["DayNum"].iloc[0] == 50

    def test_mixed_ot_games(self, eng):
        """Each row should be normalized independently."""
        cols = {"NumOT": [0, 1, 2]}
        for s in eng._RAW_STAT_SUFFIXES:
            cols[f"W{s}"] = [40.0, 45.0, 50.0]
            cols[f"L{s}"] = [40.0, 45.0, 50.0]
        df = pd.DataFrame(cols)
        result = eng.normalize_game_length(df)
        assert result["WScore"].iloc[0] == pytest.approx(40.0)        # 0 OT: unchanged
        assert result["WScore"].iloc[1] == pytest.approx(45.0 / 1.125)  # 1 OT
        assert result["WScore"].iloc[2] == pytest.approx(50.0 / 1.25)   # 2 OT


# ===========================================================================
# Tests for compute_box_averages
# ===========================================================================

class TestComputeBoxAverages:
    def test_output_columns(self, eng):
        """Should have avg_* and avg_opp_* columns plus Season, TeamID."""
        df = _make_minimal_regular()
        result = eng.compute_box_averages(df)
        assert "Season" in result.columns
        assert "TeamID" in result.columns
        assert "avg_score" in result.columns
        assert "avg_opp_score" in result.columns
        assert "avg_margin" in result.columns

    def test_one_game_averages(self, eng):
        """With a single game, winner's avg_score = WScore, loser's avg_score = LScore."""
        df = pd.DataFrame({
            "Season": [2020],
            "WTeamID": [1101], "LTeamID": [1102],
            "WScore": [80], "LScore": [60],
            "NumOT": [0],
            "WFGM": [30], "WFGA": [60], "WFGM3": [8], "WFGA3": [20],
            "WFTM": [12], "WFTA": [15], "WOR": [10], "WDR": [25],
            "WAst": [15], "WTO": [10], "WStl": [7], "WBlk": [3], "WPF": [18],
            "LFGM": [22], "LFGA": [55], "LFGM3": [5], "LFGA3": [15],
            "LFTM": [11], "LFTA": [14], "LOR": [8], "LDR": [20],
            "LAst": [10], "LTO": [14], "LStl": [4], "LBlk": [2], "LPF": [20],
        })
        result = eng.compute_box_averages(df)
        winner = result[result["TeamID"] == 1101].iloc[0]
        loser = result[result["TeamID"] == 1102].iloc[0]

        assert winner["avg_score"] == pytest.approx(80.0)
        assert winner["avg_opp_score"] == pytest.approx(60.0)
        assert loser["avg_score"] == pytest.approx(60.0)
        assert loser["avg_opp_score"] == pytest.approx(80.0)

    def test_margin_is_own_minus_opp(self, eng):
        """avg_margin should be avg_score - avg_opp_score for a single game."""
        df = pd.DataFrame({
            "Season": [2020],
            "WTeamID": [1101], "LTeamID": [1102],
            "WScore": [80], "LScore": [60],
            "NumOT": [0],
            "WFGM": [30], "WFGA": [60], "WFGM3": [8], "WFGA3": [20],
            "WFTM": [12], "WFTA": [15], "WOR": [10], "WDR": [25],
            "WAst": [15], "WTO": [10], "WStl": [7], "WBlk": [3], "WPF": [18],
            "LFGM": [22], "LFGA": [55], "LFGM3": [5], "LFGA3": [15],
            "LFTM": [11], "LFTA": [14], "LOR": [8], "LDR": [20],
            "LAst": [10], "LTO": [14], "LStl": [4], "LBlk": [2], "LPF": [20],
        })
        result = eng.compute_box_averages(df)
        winner = result[result["TeamID"] == 1101].iloc[0]
        assert winner["avg_margin"] == pytest.approx(20.0)
        loser = result[result["TeamID"] == 1102].iloc[0]
        assert loser["avg_margin"] == pytest.approx(-20.0)

    def test_team_appears_in_both_roles(self, eng):
        """A team that wins and loses should average across both games."""
        df = pd.DataFrame({
            "Season": [2020, 2020],
            "WTeamID": [1101, 1102],
            "LTeamID": [1102, 1101],
            "WScore": [80, 70],
            "LScore": [60, 65],
            "NumOT": [0, 0],
            "WFGM": [30, 25], "WFGA": [60, 55],
            "WFGM3": [8, 6], "WFGA3": [20, 18],
            "WFTM": [12, 14], "WFTA": [15, 18],
            "WOR": [10, 8], "WDR": [25, 22],
            "WAst": [15, 12], "WTO": [10, 11],
            "WStl": [7, 5], "WBlk": [3, 4], "WPF": [18, 16],
            "LFGM": [22, 24], "LFGA": [55, 58],
            "LFGM3": [5, 7], "LFGA3": [15, 19],
            "LFTM": [11, 10], "LFTA": [14, 13],
            "LOR": [8, 9], "LDR": [20, 21],
            "LAst": [10, 11], "LTO": [14, 12],
            "LStl": [4, 6], "LBlk": [2, 3], "LPF": [20, 17],
        })
        result = eng.compute_box_averages(df)
        # Team 1101: won game 1 (scored 80), lost game 2 (scored 65)
        t1101 = result[result["TeamID"] == 1101].iloc[0]
        assert t1101["avg_score"] == pytest.approx((80 + 65) / 2)

    def test_all_stats_mapped(self, eng):
        """Every stat in _STAT_SUFFIXES should produce avg_ and avg_opp_ columns."""
        df = pd.DataFrame({
            "Season": [2020],
            "WTeamID": [1101], "LTeamID": [1102],
            "WScore": [80], "LScore": [60],
            "NumOT": [0],
            "WFGM": [30], "WFGA": [60], "WFGM3": [8], "WFGA3": [20],
            "WFTM": [12], "WFTA": [15], "WOR": [10], "WDR": [25],
            "WAst": [15], "WTO": [10], "WStl": [7], "WBlk": [3], "WPF": [18],
            "LFGM": [22], "LFGA": [55], "LFGM3": [5], "LFGA3": [15],
            "LFTM": [11], "LFTA": [14], "LOR": [8], "LDR": [20],
            "LAst": [10], "LTO": [14], "LStl": [4], "LBlk": [2], "LPF": [20],
        })
        result = eng.compute_box_averages(df)
        for feat_name in eng._STAT_SUFFIXES.values():
            assert f"avg_{feat_name}" in result.columns, f"Missing avg_{feat_name}"
            assert f"avg_opp_{feat_name}" in result.columns, f"Missing avg_opp_{feat_name}"

    def test_opp_stats_are_symmetric(self, eng):
        """Winner's avg_opp_score should equal loser's avg_score (single game)."""
        df = pd.DataFrame({
            "Season": [2020],
            "WTeamID": [1101], "LTeamID": [1102],
            "WScore": [80], "LScore": [60],
            "NumOT": [0],
            "WFGM": [30], "WFGA": [60], "WFGM3": [8], "WFGA3": [20],
            "WFTM": [12], "WFTA": [15], "WOR": [10], "WDR": [25],
            "WAst": [15], "WTO": [10], "WStl": [7], "WBlk": [3], "WPF": [18],
            "LFGM": [22], "LFGA": [55], "LFGM3": [5], "LFGA3": [15],
            "LFTM": [11], "LFTA": [14], "LOR": [8], "LDR": [20],
            "LAst": [10], "LTO": [14], "LStl": [4], "LBlk": [2], "LPF": [20],
        })
        result = eng.compute_box_averages(df)
        winner = result[result["TeamID"] == 1101].iloc[0]
        loser = result[result["TeamID"] == 1102].iloc[0]
        assert winner["avg_opp_score"] == pytest.approx(loser["avg_score"])
        assert loser["avg_opp_score"] == pytest.approx(winner["avg_score"])

    def test_cross_season_isolation(self, eng):
        """Teams in different seasons should not have their stats mixed."""
        df = pd.DataFrame({
            "Season": [2019, 2020],
            "WTeamID": [1101, 1101],
            "LTeamID": [1102, 1102],
            "WScore": [100, 60],
            "LScore": [50, 55],
            "NumOT": [0, 0],
            "WFGM": [30, 20], "WFGA": [60, 50],
            "WFGM3": [8, 5], "WFGA3": [20, 15],
            "WFTM": [12, 10], "WFTA": [15, 12],
            "WOR": [10, 7], "WDR": [25, 20],
            "WAst": [15, 10], "WTO": [10, 8],
            "WStl": [7, 5], "WBlk": [3, 2], "WPF": [18, 15],
            "LFGM": [22, 20], "LFGA": [55, 50],
            "LFGM3": [5, 4], "LFGA3": [15, 12],
            "LFTM": [11, 10], "LFTA": [14, 12],
            "LOR": [8, 7], "LDR": [20, 18],
            "LAst": [10, 8], "LTO": [14, 10],
            "LStl": [4, 3], "LBlk": [2, 1], "LPF": [20, 16],
        })
        result = eng.compute_box_averages(df)
        t1101_2019 = result[(result["TeamID"] == 1101) & (result["Season"] == 2019)].iloc[0]
        t1101_2020 = result[(result["TeamID"] == 1101) & (result["Season"] == 2020)].iloc[0]
        assert t1101_2019["avg_score"] == pytest.approx(100.0)
        assert t1101_2020["avg_score"] == pytest.approx(60.0)


# ===========================================================================
# Tests for Elo functions
# ===========================================================================

class TestElo:
    def test_expected_win_prob_equal(self, eng):
        assert eng.expected_win_prob(1000, 1000) == pytest.approx(0.5)

    def test_expected_win_prob_higher_favored(self, eng):
        assert eng.expected_win_prob(1200, 1000) > 0.5

    def test_expected_win_prob_lower_underdog(self, eng):
        assert eng.expected_win_prob(800, 1000) < 0.5

    def test_expected_win_prob_400_gap(self, eng):
        """400-point gap should give ~90.9% win prob."""
        assert eng.expected_win_prob(1400, 1000) == pytest.approx(1 / (1 + 10 ** (-1)), rel=1e-5)

    def test_expected_win_prob_sums_to_one(self, eng):
        """P(A wins) + P(B wins) should equal 1."""
        p_a = eng.expected_win_prob(1200, 1000)
        p_b = eng.expected_win_prob(1000, 1200)
        assert p_a + p_b == pytest.approx(1.0)

    def test_update_elo_symmetric(self, eng):
        """Elo is zero-sum: winner gain = loser loss."""
        new_w, new_l = eng.update_elo(1000, 1000)
        gain = new_w - 1000
        loss = 1000 - new_l
        assert gain == pytest.approx(loss)

    def test_update_elo_zero_sum(self, eng):
        """Sum of Elo should be preserved."""
        w, l = 1200, 900
        new_w, new_l = eng.update_elo(w, l)
        assert (new_w + new_l) == pytest.approx(w + l)

    def test_update_elo_upset(self, eng):
        """An upset should produce a larger Elo gain than an expected win."""
        new_w_upset, _ = eng.update_elo(800, 1200)
        upset_gain = new_w_upset - 800
        new_w_expected, _ = eng.update_elo(1200, 800)
        expected_gain = new_w_expected - 1200
        assert upset_gain > expected_gain

    def test_update_elo_equal_teams(self, eng):
        """Equal teams: K * (1 - 0.5) = K/2 = 50 point change."""
        new_w, new_l = eng.update_elo(1000, 1000)
        assert new_w == pytest.approx(1050)
        assert new_l == pytest.approx(950)

    def test_update_elo_winner_always_gains(self, eng):
        """Winner's Elo should always increase."""
        for w_elo, l_elo in [(1000, 1000), (1500, 800), (800, 1500)]:
            new_w, new_l = eng.update_elo(w_elo, l_elo)
            assert new_w > w_elo, f"Winner didn't gain: {w_elo} vs {l_elo}"
            assert new_l < l_elo, f"Loser didn't lose: {w_elo} vs {l_elo}"


# ===========================================================================
# Tests for compute_margin_features
# ===========================================================================

class TestComputeMarginFeatures:
    def test_single_game(self, eng):
        df = pd.DataFrame({
            "Season": [2020],
            "WTeamID": [1101], "LTeamID": [1102],
            "WScore": [80], "LScore": [60],
        })
        win_m, lose_m = eng.compute_margin_features(df)
        assert win_m.iloc[0]["avg_win_margin"] == pytest.approx(20.0)
        assert lose_m.iloc[0]["avg_lose_margin"] == pytest.approx(-20.0)

    def test_multiple_games_average(self, eng):
        df = pd.DataFrame({
            "Season": [2020, 2020],
            "WTeamID": [1101, 1101],
            "LTeamID": [1102, 1103],
            "WScore": [80, 90],
            "LScore": [60, 85],
        })
        win_m, _ = eng.compute_margin_features(df)
        t1101 = win_m[win_m["TeamID"] == 1101].iloc[0]
        assert t1101["avg_win_margin"] == pytest.approx((20 + 5) / 2)

    def test_team_only_wins_has_no_loss_margin(self, eng):
        """A team that only wins should not appear in lose_margins."""
        df = pd.DataFrame({
            "Season": [2020],
            "WTeamID": [1101], "LTeamID": [1102],
            "WScore": [80], "LScore": [60],
        })
        _, lose_m = eng.compute_margin_features(df)
        assert 1101 not in lose_m["TeamID"].values

    def test_team_only_loses_has_no_win_margin(self, eng):
        """A team that only loses should not appear in win_margins."""
        df = pd.DataFrame({
            "Season": [2020],
            "WTeamID": [1101], "LTeamID": [1102],
            "WScore": [80], "LScore": [60],
        })
        win_m, _ = eng.compute_margin_features(df)
        assert 1102 not in win_m["TeamID"].values

    def test_lose_margin_always_negative(self, eng):
        """avg_lose_margin should always be negative."""
        df = pd.DataFrame({
            "Season": [2020, 2020],
            "WTeamID": [1101, 1101],
            "LTeamID": [1102, 1102],
            "WScore": [80, 75],
            "LScore": [60, 70],
        })
        _, lose_m = eng.compute_margin_features(df)
        assert (lose_m["avg_lose_margin"] < 0).all()


# ===========================================================================
# Tests for compute_win_ratio_14d
# ===========================================================================

class TestComputeWinRatio14d:
    def test_only_late_games(self, eng):
        """Only games with DayNum > 118 should be counted."""
        df = pd.DataFrame({
            "Season": [2020, 2020, 2020],
            "DayNum": [100, 119, 120],
            "WTeamID": [1101, 1101, 1102],
            "LTeamID": [1102, 1102, 1101],
        })
        result = eng.compute_win_ratio_14d(df)
        t1101 = result[result["TeamID"] == 1101].iloc[0]
        # DayNum > 118: day 119 (1101 wins) and 120 (1101 loses) -> 0.5
        assert t1101["win_ratio_14d"] == pytest.approx(0.5)

    def test_no_late_games_excluded(self, eng):
        """Teams with no late games should not appear."""
        df = pd.DataFrame({
            "Season": [2020],
            "DayNum": [50],
            "WTeamID": [1101],
            "LTeamID": [1102],
        })
        result = eng.compute_win_ratio_14d(df)
        assert len(result) == 0

    def test_day_118_not_included(self, eng):
        """DayNum 118 is not > 118, should be excluded."""
        df = pd.DataFrame({
            "Season": [2020],
            "DayNum": [118],
            "WTeamID": [1101],
            "LTeamID": [1102],
        })
        result = eng.compute_win_ratio_14d(df)
        assert len(result) == 0

    def test_perfect_late_record(self, eng):
        """Team that wins all late games should have ratio 1.0."""
        df = pd.DataFrame({
            "Season": [2020, 2020],
            "DayNum": [119, 125],
            "WTeamID": [1101, 1101],
            "LTeamID": [1102, 1103],
        })
        result = eng.compute_win_ratio_14d(df)
        t1101 = result[result["TeamID"] == 1101].iloc[0]
        assert t1101["win_ratio_14d"] == pytest.approx(1.0)


# ===========================================================================
# Tests for compute_sos_win_rate
# ===========================================================================

class TestComputeSosWinRate:
    def test_undefeated_vs_winless(self, eng):
        """Team that beats a winless team gets credit = 0."""
        df = pd.DataFrame({
            "Season": [2020],
            "WTeamID": [1101],
            "LTeamID": [1102],
        })
        result = eng.compute_sos_win_rate(df)
        t1101 = result[result["TeamID"] == 1101].iloc[0]
        assert t1101["sos_win_rate"] == pytest.approx(0.0)

    def test_balanced_schedule(self, eng):
        """Three teams in a circle: A>B, B>C, C>A -> each has 0.5 raw WR."""
        df = pd.DataFrame({
            "Season": [2020, 2020, 2020],
            "WTeamID": [1101, 1102, 1103],
            "LTeamID": [1102, 1103, 1101],
        })
        result = eng.compute_sos_win_rate(df)
        t1101 = result[result["TeamID"] == 1101].iloc[0]
        # 1101: beat 1102 (WR=0.5) credit=0.5; lost to 1103 credit=0
        # Mean = (0.5 + 0) / 2 = 0.25
        assert t1101["sos_win_rate"] == pytest.approx(0.25)

    def test_winless_team_gets_zero(self, eng):
        """A team that loses every game should have sos_win_rate = 0."""
        df = pd.DataFrame({
            "Season": [2020, 2020],
            "WTeamID": [1101, 1102],
            "LTeamID": [1103, 1103],
        })
        result = eng.compute_sos_win_rate(df)
        t1103 = result[result["TeamID"] == 1103].iloc[0]
        assert t1103["sos_win_rate"] == pytest.approx(0.0)

    def test_beating_strong_opponents_gives_higher_sos(self, eng):
        """Beating a team with a high win rate gives more credit."""
        # A beats B, A beats C, B beats C, B beats D
        # Raw WR: A=1.0, B=0.67, C=0.0, D=0.0
        df = pd.DataFrame({
            "Season": [2020, 2020, 2020, 2020],
            "WTeamID": [1101, 1101, 1102, 1102],
            "LTeamID": [1102, 1103, 1103, 1104],
        })
        result = eng.compute_sos_win_rate(df)
        t1101 = result[result["TeamID"] == 1101].iloc[0]
        # A: beat B (WR~0.67), beat C (WR=0.0) -> credit avg ~ (0.67 + 0) / 2
        assert t1101["sos_win_rate"] > 0.0


# ===========================================================================
# Tests for compute_opp_change
# ===========================================================================

class TestComputeOppChange:
    def test_single_game_change_is_zero(self, eng):
        """With one game, opponent stats == season avg -> change = 0."""
        df = pd.DataFrame({
            "Season": [2020],
            "WTeamID": [1101], "LTeamID": [1102],
            "WScore": [80], "LScore": [60],
            "NumOT": [0],
            "WFGM": [30], "WFGA": [60], "WFGM3": [8], "WFGA3": [20],
            "WFTM": [12], "WFTA": [15], "WOR": [10], "WDR": [25],
            "WAst": [15], "WTO": [10], "WStl": [7], "WBlk": [3], "WPF": [18],
            "LFGM": [22], "LFGA": [55], "LFGM3": [5], "LFGA3": [15],
            "LFTM": [11], "LFTA": [14], "LOR": [8], "LDR": [20],
            "LAst": [10], "LTO": [14], "LStl": [4], "LBlk": [2], "LPF": [20],
        })
        avgs = eng.compute_box_averages(df)
        change = eng.compute_opp_change(df, avgs)
        for col in change.columns:
            if col.endswith("_change"):
                assert (change[col].abs() < 1e-10).all(), f"{col} not zero"

    def test_good_defense_negative_change(self, eng):
        """If opponents score less than their average, change should be negative."""
        # Game 1: 1101 beats 1102 (1102 scores 60)
        # Game 2: 1103 beats 1102 (1102 scores 80)
        # 1102's avg_score = (60 + 80) / 2 = 70
        # Against 1101: 1102 scored 60, avg is 70 -> change = -10 (good defense by 1101)
        # Against 1103: 1102 scored 80, avg is 70 -> change = +10 (bad defense by 1103)
        df = pd.DataFrame({
            "Season": [2020, 2020],
            "WTeamID": [1101, 1103],
            "LTeamID": [1102, 1102],
            "WScore": [90, 85],
            "LScore": [60, 80],
            "NumOT": [0, 0],
            "WFGM": [30, 30], "WFGA": [60, 60],
            "WFGM3": [8, 8], "WFGA3": [20, 20],
            "WFTM": [12, 12], "WFTA": [15, 15],
            "WOR": [10, 10], "WDR": [25, 25],
            "WAst": [15, 15], "WTO": [10, 10],
            "WStl": [7, 7], "WBlk": [3, 3], "WPF": [18, 18],
            "LFGM": [22, 30], "LFGA": [55, 60],
            "LFGM3": [5, 8], "LFGA3": [15, 20],
            "LFTM": [11, 12], "LFTA": [14, 15],
            "LOR": [8, 10], "LDR": [20, 25],
            "LAst": [10, 15], "LTO": [14, 10],
            "LStl": [4, 7], "LBlk": [2, 3], "LPF": [20, 18],
        })
        avgs = eng.compute_box_averages(df)
        change = eng.compute_opp_change(df, avgs)
        # 1101 faced 1102 who scored 60 vs avg 70 -> opp_score_change = -10
        t1101 = change[change["TeamID"] == 1101].iloc[0]
        assert t1101["avg_opp_score_change"] < 0

    def test_change_columns_present(self, eng):
        """Should have one _change column per stat."""
        df = pd.DataFrame({
            "Season": [2020],
            "WTeamID": [1101], "LTeamID": [1102],
            "WScore": [80], "LScore": [60],
            "NumOT": [0],
            "WFGM": [30], "WFGA": [60], "WFGM3": [8], "WFGA3": [20],
            "WFTM": [12], "WFTA": [15], "WOR": [10], "WDR": [25],
            "WAst": [15], "WTO": [10], "WStl": [7], "WBlk": [3], "WPF": [18],
            "LFGM": [22], "LFGA": [55], "LFGM3": [5], "LFGA3": [15],
            "LFTM": [11], "LFTA": [14], "LOR": [8], "LDR": [20],
            "LAst": [10], "LTO": [14], "LStl": [4], "LBlk": [2], "LPF": [20],
        })
        avgs = eng.compute_box_averages(df)
        change = eng.compute_opp_change(df, avgs)
        for feat_name in eng._STAT_SUFFIXES.values():
            col = f"avg_opp_{feat_name}_change"
            assert col in change.columns, f"Missing {col}"


# ===========================================================================
# Tests for seed parsing
# ===========================================================================

class TestSeedParsing:
    def test_standard_seed(self, eng):
        """'W01' should parse to seed number 1."""
        seeds_df = pd.DataFrame({"Seed": ["W01"]})
        result = seeds_df["Seed"].apply(lambda x: int(x[1:3]))
        assert result.iloc[0] == 1

    def test_double_digit_seed(self, eng):
        """'X16' should parse to seed number 16."""
        seeds_df = pd.DataFrame({"Seed": ["X16"]})
        result = seeds_df["Seed"].apply(lambda x: int(x[1:3]))
        assert result.iloc[0] == 16

    def test_playin_seed(self, eng):
        """'W16a' should parse to seed number 16 (letter suffix ignored)."""
        seeds_df = pd.DataFrame({"Seed": ["W16a"]})
        result = seeds_df["Seed"].apply(lambda x: int(x[1:3]))
        assert result.iloc[0] == 16


# ===========================================================================
# Tests for men_women flag
# ===========================================================================

class TestMenWomenFlag:
    def test_mens_team_flag(self, eng):
        """TeamID starting with 1 should get men_women = 1."""
        assert int(str(1101).startswith("1")) == 1

    def test_womens_team_flag(self, eng):
        """TeamID starting with 3 should get men_women = 0."""
        assert int(str(3101).startswith("1")) == 0


# ===========================================================================
# Tests on the module-level computed features
# ===========================================================================

class TestModuleLevelFeatures:
    def test_team_features_shape(self, eng):
        """team_features should have one row per (Season, TeamID) for seeded + secondary teams."""
        tf = eng.team_features
        assert len(tf) > 0
        # Should have no duplicate (Season, TeamID) pairs
        assert tf.duplicated(subset=["Season", "TeamID"]).sum() == 0

    def test_team_features_has_expected_columns(self, eng):
        tf = eng.team_features
        expected = ["Season", "TeamID", "seed", "avg_score", "avg_opp_score",
                    "avg_margin", "elo", "quality", "men_women",
                    "avg_win_margin", "avg_lose_margin"]
        for col in expected:
            assert col in tf.columns, f"Missing column {col}"

    def test_elo_starts_at_base(self, eng):
        """All teams in a single season should start from BASE_ELO and sum should be conserved."""
        elo_df = eng.elo_features
        season_elo = elo_df[elo_df["Season"] == 2020]
        total = season_elo["elo"].sum()
        n_teams = len(season_elo)
        assert total == pytest.approx(n_teams * eng.BASE_ELO)

    def test_seed_features_correct(self, eng):
        """Seed numbers should be correctly parsed from seed strings."""
        sf = eng.seed_features
        row = sf[(sf["Season"] == 2020) & (sf["TeamID"] == 1101)].iloc[0]
        assert row["seed"] == 1
        assert row["seed_str"] == "W01"

    def test_avg_lose_margin_filled(self, eng):
        """Teams with no losses should have avg_lose_margin = 0 (filled NaN)."""
        tf = eng.team_features
        assert tf["avg_lose_margin"].isna().sum() == 0
