"""
Extract 538 NCAA tournament forecasts from the date right after all
play-in games are finished, before the Round of 64 begins.

Logic:
  For each year's CSV and each gender, find the first forecast_date where
  that gender's field has exactly 64 teams alive (play-in resolved, no
  Rd-of-64 results yet). Men and women may have different target dates
  since their tournaments run on different schedules.
"""

import csv
import pathlib
from collections import defaultdict

GOTO_DIR = pathlib.Path(__file__).parent


def get_post_playin_date(rows: list[dict]) -> str:
    """Return the first forecast_date where exactly 64 teams are alive.

    This corresponds to the moment after play-in games are complete but
    before any Round-of-64 games have been played.
    """
    by_date: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_date[row["forecast_date"]].append(row)

    for date in sorted(by_date):
        alive = sum(1 for r in by_date[date] if r["team_alive"] == "1")
        if alive == 64:
            return date

    raise ValueError("No post-play-in date found")


def main():
    files = sorted(GOTO_DIR.glob("fivethirtyeight[0-9]*.csv"))
    all_rows: list[dict] = []

    print(f"Found {len(files)} 538 forecast files\n")
    for f in files:
        year = int(f.stem.replace("fivethirtyeight", ""))
        with open(f, newline="") as fh:
            data = list(csv.DictReader(fh))

        # Split by gender
        by_gender: dict[str, list[dict]] = defaultdict(list)
        for row in data:
            by_gender[row["gender"]].append(row)

        for gender in sorted(by_gender):
            target_date = get_post_playin_date(by_gender[gender])
            rows = [r for r in by_gender[gender]
                    if r["forecast_date"] == target_date and r["team_alive"] == "1"]
            for r in rows:
                r["Season"] = year
            print(f"  {f.name} {gender:6s}: forecast_date={target_date}  ({len(rows)} rows)")
            all_rows.extend(rows)

    # Write combined CSV
    out_path = GOTO_DIR / "fivethirtyeight_post_playin.csv"
    # Collect union of all fields across years (order: Season first, then stable order)
    seen = set()
    fieldnames = ["Season"]
    seen.add("Season")
    for row in all_rows:
        for k in row:
            if k not in seen:
                fieldnames.append(k)
                seen.add(k)
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nWrote {len(all_rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
