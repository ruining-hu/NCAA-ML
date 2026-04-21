"""
Unit tests for features/matchups.py

matchups.py can be imported directly since its heavy operations are behind
functions (not top-level). We test the pure functions with synthetic data.
"""

from collections import defaultdict
from unittest import mock

import pandas as pd
import pytest

from features.matchups import (
    _get_round_of_match,
    double_games,
    _compute_h2h,
    load_tourney_results,
    load_secondary_tourney_results,
    _join_features,
)
from features.constants import MEN_SEASON_START, WOMEN_SEASON_START


# ===========================================================================
# Tests for double_games
# ===========================================================================

class TestDoubleGames:
    def test_doubles_row_count(self):
        games = pd.DataFrame({
            "Season": [2020],
            "DayNum": [136],
            "WTeamID": [1101],
            "LTeamID": [1102],
            "WScore": [80],
            "LScore": [60],
        })
        result = double_games(games)
        assert len(result) == 2

    def test_score_diff_signs(self):
        games = pd.DataFrame({
            "Season": [2020],
            "DayNum": [136],
            "WTeamID": [1101],
            "LTeamID": [1102],
            "WScore": [80],
            "LScore": [60],
        })
        result = double_games(games)
        assert result.iloc[0]["ScoreDiff"] == 20
        assert result.iloc[1]["ScoreDiff"] == -20

    def test_team_ids_swapped(self):
        games = pd.DataFrame({
            "Season": [2020],
            "DayNum": [136],
            "WTeamID": [1101],
            "LTeamID": [1102],
            "WScore": [80],
            "LScore": [60],
        })
        result = double_games(games)
        assert result.iloc[0]["T1_TeamID"] == 1101
        assert result.iloc[0]["T2_TeamID"] == 1102
        assert result.iloc[1]["T1_TeamID"] == 1102
        assert result.iloc[1]["T2_TeamID"] == 1101

    def test_output_columns(self):
        games = pd.DataFrame({
            "Season": [2020],
            "DayNum": [136],
            "WTeamID": [1101],
            "LTeamID": [1102],
            "WScore": [80],
            "LScore": [60],
        })
        result = double_games(games)
        assert set(result.columns) == {"Season", "DayNum", "T1_TeamID", "T2_TeamID", "ScoreDiff"}

    def test_multiple_games(self):
        games = pd.DataFrame({
            "Season": [2020, 2020, 2020],
            "DayNum": [136, 137, 138],
            "WTeamID": [1101, 1102, 1103],
            "LTeamID": [1104, 1105, 1106],
            "WScore": [80, 70, 90],
            "LScore": [60, 65, 85],
        })
        result = double_games(games)
        assert len(result) == 6

    def test_with_source_column(self):
        """When source column is present, it should be preserved."""
        games = pd.DataFrame({
            "Season": [2020],
            "DayNum": [136],
            "WTeamID": [1101],
            "LTeamID": [1102],
            "WScore": [80],
            "LScore": [60],
            "source": ["ncaa"],
        })
        result = double_games(games)
        assert "source" in result.columns
        assert len(result) == 2
        assert (result["source"] == "ncaa").all()

    def test_score_diff_magnitude(self):
        """ScoreDiff magnitude should be same in both views."""
        games = pd.DataFrame({
            "Season": [2020],
            "DayNum": [136],
            "WTeamID": [1101],
            "LTeamID": [1102],
            "WScore": [80],
            "LScore": [60],
        })
        result = double_games(games)
        assert abs(result.iloc[0]["ScoreDiff"]) == abs(result.iloc[1]["ScoreDiff"])

    def test_score_diff_sum_is_zero(self):
        """Sum of ScoreDiff across both views of each game should be zero."""
        games = pd.DataFrame({
            "Season": [2020, 2020],
            "DayNum": [136, 137],
            "WTeamID": [1101, 1103],
            "LTeamID": [1102, 1104],
            "WScore": [80, 75],
            "LScore": [60, 70],
        })
        result = double_games(games)
        assert result["ScoreDiff"].sum() == pytest.approx(0)


# ===========================================================================
# Tests for _get_round_of_match
# ===========================================================================

class TestGetRoundOfMatch:
    def test_first_four_play_in(self):
        assert _get_round_of_match("W16a", "W16b") == 1

    def test_first_round_1_vs_16(self):
        assert _get_round_of_match("W01", "W16") == 2

    def test_first_round_8_vs_9(self):
        assert _get_round_of_match("W08", "W09") == 2

    def test_second_round_1_vs_8(self):
        assert _get_round_of_match("W01", "W08") == 3

    def test_sweet_sixteen_1_vs_4(self):
        assert _get_round_of_match("W01", "W04") == 4

    def test_elite_eight_1_vs_2(self):
        assert _get_round_of_match("W01", "W02") == 5

    def test_final_four_same_side(self):
        assert _get_round_of_match("W01", "X01") == 6

    def test_championship_opposite_side(self):
        assert _get_round_of_match("W01", "Y01") == 7

    def test_final_four_yz(self):
        assert _get_round_of_match("Y01", "Z01") == 6

    def test_championship_xz(self):
        assert _get_round_of_match("X01", "Z02") == 7

    def test_championship_wy(self):
        assert _get_round_of_match("W03", "Y05") == 7

    def test_symmetric(self):
        assert _get_round_of_match("W01", "W08") == _get_round_of_match("W08", "W01")
        assert _get_round_of_match("W01", "X01") == _get_round_of_match("X01", "W01")

    def test_5_vs_12_same_region(self):
        assert _get_round_of_match("W05", "W12") == 2

    def test_4_vs_5_same_region(self):
        assert _get_round_of_match("W04", "W05") == 3

    def test_3_vs_6_same_region(self):
        assert _get_round_of_match("W03", "W06") == 3

    def test_1_vs_5_same_region(self):
        assert _get_round_of_match("W01", "W05") == 4

    def test_3_vs_7_same_region(self):
        assert _get_round_of_match("W03", "W07") == 4

    def test_first_four_only_when_suffix_present(self):
        """Two seeds with same number but no letter suffix should NOT be round 1."""
        # "W16" vs "W16" would be same team — edge case.
        # But "W11a" vs "W11b" should be First Four.
        assert _get_round_of_match("W11a", "W11b") == 1

    def test_2_vs_15_first_round(self):
        assert _get_round_of_match("W02", "W15") == 2

    def test_7_vs_10_first_round(self):
        assert _get_round_of_match("W07", "W10") == 2

    def test_6_vs_11_first_round(self):
        assert _get_round_of_match("W06", "W11") == 2

    def test_2_vs_7_round_of_32(self):
        """2 vs 7 in same region -> R32 (round 3). Slots 7 & 8 converge in R32."""
        assert _get_round_of_match("W02", "W07") == 3

    def test_all_same_region_pairs_have_valid_round(self):
        """Every pair within a region should return a round between 2 and 5."""
        for s1 in range(1, 17):
            for s2 in range(s1 + 1, 17):
                rd = _get_round_of_match(f"W{s1:02d}", f"W{s2:02d}")
                assert 2 <= rd <= 5, f"Seeds {s1} vs {s2} gave round {rd}"

    def test_cross_region_always_6_or_7(self):
        """Teams from different regions should meet in round 6 or 7."""
        regions = ["W", "X", "Y", "Z"]
        for i, r1 in enumerate(regions):
            for r2 in regions[i + 1:]:
                rd = _get_round_of_match(f"{r1}01", f"{r2}01")
                assert rd in (6, 7), f"Regions {r1} vs {r2} gave round {rd}"


# ===========================================================================
# Tests for _compute_h2h
# ===========================================================================

class TestComputeH2H:
    @staticmethod
    def _empty_reg():
        return pd.DataFrame({
            "Season": pd.Series([], dtype=int),
            "WTeamID": pd.Series([], dtype=int),
            "LTeamID": pd.Series([], dtype=int),
        })

    def test_no_prior_meetings(self):
        matchups = pd.DataFrame({
            "Season": [2020],
            "T1_TeamID": [1101],
            "T2_TeamID": [1102],
        })
        empty = self._empty_reg()
        with mock.patch("features.matchups.pd.read_csv", side_effect=[empty, empty]):
            result = _compute_h2h(matchups)
        assert result.iloc[0] == pytest.approx(0.5)

    def test_one_win(self):
        matchups = pd.DataFrame({
            "Season": [2020],
            "T1_TeamID": [1101],
            "T2_TeamID": [1102],
        })
        reg = pd.DataFrame({
            "Season": [2020],
            "WTeamID": [1101],
            "LTeamID": [1102],
        })
        with mock.patch("features.matchups.pd.read_csv", side_effect=[reg, self._empty_reg()]):
            result = _compute_h2h(matchups)
        assert result.iloc[0] == pytest.approx(2 / 3)

    def test_one_loss(self):
        matchups = pd.DataFrame({
            "Season": [2020],
            "T1_TeamID": [1101],
            "T2_TeamID": [1102],
        })
        reg = pd.DataFrame({
            "Season": [2020],
            "WTeamID": [1102],
            "LTeamID": [1101],
        })
        with mock.patch("features.matchups.pd.read_csv", side_effect=[reg, self._empty_reg()]):
            result = _compute_h2h(matchups)
        assert result.iloc[0] == pytest.approx(1 / 3)

    def test_two_wins_one_loss(self):
        matchups = pd.DataFrame({
            "Season": [2020],
            "T1_TeamID": [1101],
            "T2_TeamID": [1102],
        })
        reg = pd.DataFrame({
            "Season": [2020, 2020, 2020],
            "WTeamID": [1101, 1101, 1102],
            "LTeamID": [1102, 1102, 1101],
        })
        with mock.patch("features.matchups.pd.read_csv", side_effect=[reg, self._empty_reg()]):
            result = _compute_h2h(matchups)
        assert result.iloc[0] == pytest.approx(3 / 5)

    def test_h2h_is_complement_when_reversed(self):
        """h2h(A,B) + h2h(B,A) should equal 1.0 (same season meetings)."""
        matchups = pd.DataFrame({
            "Season": [2020, 2020],
            "T1_TeamID": [1101, 1102],
            "T2_TeamID": [1102, 1101],
        })
        reg = pd.DataFrame({
            "Season": [2020, 2020],
            "WTeamID": [1101, 1102],
            "LTeamID": [1102, 1101],
        })
        with mock.patch("features.matchups.pd.read_csv", side_effect=[reg, self._empty_reg()]):
            result = _compute_h2h(matchups)
        assert result.iloc[0] + result.iloc[1] == pytest.approx(1.0)

    def test_cross_season_isolation(self):
        """H2H from a different season should not count."""
        matchups = pd.DataFrame({
            "Season": [2020],
            "T1_TeamID": [1101],
            "T2_TeamID": [1102],
        })
        # The win happened in 2019, not 2020
        reg = pd.DataFrame({
            "Season": [2019],
            "WTeamID": [1101],
            "LTeamID": [1102],
        })
        with mock.patch("features.matchups.pd.read_csv", side_effect=[reg, self._empty_reg()]):
            result = _compute_h2h(matchups)
        # No meetings in 2020 -> Laplace prior 0.5
        assert result.iloc[0] == pytest.approx(0.5)


# ===========================================================================
# Tests for load_tourney_results
# ===========================================================================

class TestLoadTourneyResults:
    def test_filters_by_season(self):
        """Men's results before MEN_SEASON_START and women's before WOMEN_SEASON_START excluded."""
        men = pd.DataFrame({
            "Season": [MEN_SEASON_START - 1, MEN_SEASON_START, 2020],
            "WTeamID": [1101, 1102, 1103],
            "LTeamID": [1104, 1105, 1106],
            "WScore": [80, 70, 90],
            "LScore": [60, 65, 85],
        })
        women = pd.DataFrame({
            "Season": [WOMEN_SEASON_START - 1, WOMEN_SEASON_START, 2020],
            "WTeamID": [3101, 3102, 3103],
            "LTeamID": [3104, 3105, 3106],
            "WScore": [80, 70, 90],
            "LScore": [60, 65, 85],
        })
        with mock.patch("features.matchups.pd.read_csv", side_effect=[men, women]):
            result = load_tourney_results()
        # Should exclude one men's row and one women's row
        assert len(result) == 4
        assert (MEN_SEASON_START - 1) not in result["Season"].values
        assert (WOMEN_SEASON_START - 1) not in result["Season"].values

    def test_returns_combined_genders(self):
        """Should combine both men's and women's results."""
        men = pd.DataFrame({
            "Season": [2020], "WTeamID": [1101], "LTeamID": [1102],
            "WScore": [80], "LScore": [60],
        })
        women = pd.DataFrame({
            "Season": [2020], "WTeamID": [3101], "LTeamID": [3102],
            "WScore": [70], "LScore": [65],
        })
        with mock.patch("features.matchups.pd.read_csv", side_effect=[men, women]):
            result = load_tourney_results()
        assert len(result) == 2
        assert 1101 in result["WTeamID"].values
        assert 3101 in result["WTeamID"].values


# ===========================================================================
# Tests for load_secondary_tourney_results
# ===========================================================================

class TestLoadSecondaryTourneyResults:
    def test_filters_by_season(self):
        men = pd.DataFrame({
            "Season": [MEN_SEASON_START - 1, 2020],
            "WTeamID": [1101, 1102], "LTeamID": [1103, 1104],
            "WScore": [80, 70], "LScore": [60, 65],
            "SecondaryTourney": ["NIT", "CBI"],
        })
        women = pd.DataFrame({
            "Season": [WOMEN_SEASON_START - 1, 2020],
            "WTeamID": [3101, 3102], "LTeamID": [3103, 3104],
            "WScore": [80, 70], "LScore": [60, 65],
            "SecondaryTourney": ["WBI", "WNIT"],
        })
        with mock.patch("features.matchups.pd.read_csv", side_effect=[men, women]):
            result = load_secondary_tourney_results()
        assert len(result) == 2


# ===========================================================================
# Tests for _join_features
# ===========================================================================

class TestJoinFeatures:
    def test_features_prefixed(self):
        """Team features should be prefixed with T1_ and T2_."""
        matchups = pd.DataFrame({
            "Season": [2020],
            "T1_TeamID": [1101],
            "T2_TeamID": [1102],
            "ScoreDiff": [20],
            "DayNum": [136],
        })
        team_features = pd.DataFrame({
            "Season": [2020, 2020],
            "TeamID": [1101, 1102],
            "elo": [1100, 1050],
            "seed": [1, 2],
            "men_women": [1, 1],
        })
        # Mock the h2h CSV reads
        empty = pd.DataFrame({
            "Season": pd.Series([], dtype=int),
            "WTeamID": pd.Series([], dtype=int),
            "LTeamID": pd.Series([], dtype=int),
        })
        with mock.patch("features.matchups.pd.read_csv", side_effect=[empty, empty]):
            result = _join_features(matchups, team_features)
        assert "T1_elo" in result.columns
        assert "T2_elo" in result.columns
        assert "T1_seed" in result.columns
        assert "T2_seed" in result.columns
        assert result["T1_elo"].iloc[0] == 1100
        assert result["T2_elo"].iloc[0] == 1050

    def test_men_women_not_duplicated(self):
        """men_women should appear once (not as T1_men_women / T2_men_women)."""
        matchups = pd.DataFrame({
            "Season": [2020],
            "T1_TeamID": [1101],
            "T2_TeamID": [1102],
            "ScoreDiff": [20],
            "DayNum": [136],
        })
        team_features = pd.DataFrame({
            "Season": [2020, 2020],
            "TeamID": [1101, 1102],
            "elo": [1100, 1050],
            "men_women": [1, 1],
        })
        empty = pd.DataFrame({
            "Season": pd.Series([], dtype=int),
            "WTeamID": pd.Series([], dtype=int),
            "LTeamID": pd.Series([], dtype=int),
        })
        with mock.patch("features.matchups.pd.read_csv", side_effect=[empty, empty]):
            result = _join_features(matchups, team_features)
        assert "men_women" in result.columns
        assert "T1_men_women" not in result.columns
        assert "T2_men_women" not in result.columns

    def test_h2h_computed(self):
        """h2h_win_pct column should be present after join."""
        matchups = pd.DataFrame({
            "Season": [2020],
            "T1_TeamID": [1101],
            "T2_TeamID": [1102],
            "ScoreDiff": [20],
            "DayNum": [136],
        })
        team_features = pd.DataFrame({
            "Season": [2020, 2020],
            "TeamID": [1101, 1102],
            "elo": [1100, 1050],
            "men_women": [1, 1],
        })
        empty = pd.DataFrame({
            "Season": pd.Series([], dtype=int),
            "WTeamID": pd.Series([], dtype=int),
            "LTeamID": pd.Series([], dtype=int),
        })
        with mock.patch("features.matchups.pd.read_csv", side_effect=[empty, empty]):
            result = _join_features(matchups, team_features)
        assert "h2h_win_pct" in result.columns


# ===========================================================================
# Tests for constants
# ===========================================================================

class TestConstants:
    def test_men_season_start(self):
        assert MEN_SEASON_START == 2004

    def test_women_season_start(self):
        assert WOMEN_SEASON_START == 2010
