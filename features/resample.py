"""
resample.py

Post-processes matchup CSVs to oversample recent and high-value rows:

1. Double all NCAA tournament rows from season 2021 onwards (inclusive).
2. Double all rows (any source) from seasons 2024 and 2025.

Rows matching both criteria are doubled twice (4x total weight).

Reads matchups*.csv files and overwrites them in-place.

Usage
-----
    uv run python features/resample.py
"""

from pathlib import Path

import pandas as pd

FEATURES = Path(__file__).resolve().parent

MATCHUP_FILES = [
    "matchups.csv",
    "matchups_normalized.csv",
    "matchups_extended.csv",
    "matchups_extended_normalized.csv",
]


def resample(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with targeted rows duplicated."""
    parts = [df]

    # 1. Double NCAA tournament rows from 2021+
    if "source" in df.columns:
        ncaa_recent = df[(df["source"] == "ncaa") & (df["Season"] >= 2021)]
    else:
        # Non-extended files are NCAA-only
        ncaa_recent = df[df["Season"] >= 2021]
    parts.append(ncaa_recent)

    # 2. Double all rows from 2024 and 2025
    recent_seasons = df[df["Season"].isin([2024, 2025])]
    parts.append(recent_seasons)

    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["Season", "DayNum"]).reset_index(drop=True)
    return out


def main():
    for fname in MATCHUP_FILES:
        path = FEATURES / fname
        if not path.exists():
            print(f"Skipping {fname} (not found)")
            continue
        df = pd.read_csv(path)
        n_before = len(df)
        df = resample(df)
        print(f"{fname}: {n_before} → {len(df)} rows (+{len(df) - n_before})")
        df.to_csv(path, index=False)


if __name__ == "__main__":
    main()
