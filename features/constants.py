"""Single source of truth for meta columns excluded from model features.

These are identifiers, targets, string columns, and flags that should never
be used as numeric features.  Model scripts import this list and extend it
locally if they need to exclude additional columns (e.g. seed_diff).
"""

MEN_SEASON_START = 2004
WOMEN_SEASON_START = 2010

META_COLS = [
    "Season", "DayNum", "T1_TeamID", "T2_TeamID",
    "ScoreDiff", "men_women", "T1_seed_str", "T2_seed_str",
    "T1_loc",
]
