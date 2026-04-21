"""
Combine 538 post-play-in forecasts and the new Elo probability tables
into a single CSV with unified round columns.

Output columns:
  Season, gender, team_name, TeamID, rd1, rd2, rd3, rd4, rd5, rd6

Rounds are the Round of 64 through Championship (rd1=R64, rd6=Final).
  - 538 data: rd1_win=play-in → drop; rd2_win→rd1 ... rd7_win→rd6
  - New data: rd1_win→rd1 ... rd6_win→rd6  (already post-play-in)

TeamID is resolved from data/MTeamSpellings.csv and data/WTeamSpellings.csv.
"""

import csv
import pathlib
import re

ROOT = pathlib.Path(__file__).parent.parent
GOTO_DIR = ROOT / "goto"
DATA_DIR = ROOT / "data"

ROUND_COLS = ["rd1", "rd2", "rd3", "rd4", "rd5", "rd6"]

# Manual overrides for names that don't match any spelling file variant
NAME_OVERRIDES: dict[str, dict[str, str]] = {
    "mens": {
        "saint marys": "saint mary's",
        "saint peters": "saint peter's",
        "nc state": "north carolina state",
        "ole miss": "mississippi",
        "siu edwardsville": "siu-edwardsville",
        "nebraska omaha": "nebraska-omaha",
        "unc wilmington": "north carolina-wilmington",
        "st-johns": "st john's (ny)",
        "saint-marys": "saint mary's (ca)",
    },
    "womens": {
        "am corpus christi": "a&m-corpus christi",
        "fdu": "fairleigh dickinson",
    },
}


def build_spelling_lookup() -> dict[str, dict[str, int]]:
    """Build per-gender lowercase team-name → TeamID lookups."""
    lookups: dict[str, dict[str, int]] = {"mens": {}, "womens": {}}
    for fname, gender in [("MTeamSpellings.csv", "mens"), ("WTeamSpellings.csv", "womens")]:
        with open(DATA_DIR / fname, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                lookups[gender][row["TeamNameSpelling"].strip().lower()] = int(row["TeamID"])
    return lookups


def resolve_team_id(name: str, gender: str, lookups: dict[str, dict[str, int]]) -> int | None:
    """Try to find a Kaggle TeamID for a team name."""
    lookup = lookups[gender]
    key = name.strip().lower()
    # Apply manual overrides first
    overrides = NAME_OVERRIDES.get(gender, {})
    if key in overrides:
        key = overrides[key]
    # Try exact match first, then common transformations
    variants = [
        key,
        key.replace(".", ""),
        key.replace("'", ""),
        key.replace("-", " "),
        key.replace("st.", "st"),
        key.replace("saint ", "st "),
        key.replace("st. ", "st "),
        key.replace(" (", "-").replace(")", ""),  # "Miami (FL)" -> "miami-fl"
    ]
    for variant in variants:
        if variant in lookup:
            return lookup[variant]
    return None


def load_538_rows(lookup: dict[str, dict[str, int]]) -> list[dict]:
    """Load 538 post-play-in data, remap rounds, resolve TeamIDs."""
    rows = []
    with open(GOTO_DIR / "fivethirtyeight_post_playin.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            # 538 rd1=play-in, rd2=R64 ... rd7=championship
            out = {
                "Season": int(row["Season"]),
                "gender": row["gender"],
                "team_name": row["team_name"],
                "TeamID": resolve_team_id(row["team_name"], row["gender"], lookup),
                "source": "538",
                "rd1": row["rd2_win"],
                "rd2": row["rd3_win"],
                "rd3": row["rd4_win"],
                "rd4": row["rd5_win"],
                "rd5": row["rd6_win"],
                "rd6": row["rd7_win"],
            }
            rows.append(out)
    return rows


def build_playin_winner_lookup() -> dict[tuple[int, str, str], str]:
    """Map (Season, gender, placeholder) -> play-in winner's TeamName.

    Placeholders in the Elo prob tables look like "W16", "Y10", etc.,
    meaning region + seed.  We match them to the play-in seed slots
    (seeds with an 'a'/'b' suffix), then find who actually won that
    play-in game from the tournament results.
    """
    # Load seeds
    seeds: dict[tuple[int, str, str], int] = {}  # (Season, gender, SeedStr) -> TeamID
    for fname, gender in [("MNCAATourneySeeds.csv", "mens"), ("WNCAATourneySeeds.csv", "womens")]:
        with open(DATA_DIR / fname, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                seeds[(int(row["Season"]), gender, row["Seed"])] = int(row["TeamID"])

    # Load team names
    team_names: dict[int, str] = {}
    for fname in ("MTeams.csv", "WTeams.csv"):
        with open(DATA_DIR / fname, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                team_names[int(row["TeamID"])] = row["TeamName"]

    # Load tournament results
    results: list[tuple[int, str, int, int, int]] = []  # (Season, gender, DayNum, WTeamID, LTeamID)
    for fname, gender in [("MNCAATourneyCompactResults.csv", "mens"), ("WNCAATourneyCompactResults.csv", "womens")]:
        with open(DATA_DIR / fname, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                results.append((int(row["Season"]), gender, int(row["DayNum"]),
                                int(row["WTeamID"]), int(row["LTeamID"])))

    # For each season+gender, identify play-in games (earliest DayNum games beyond 63)
    # and map placeholder -> winner name
    from collections import defaultdict
    games_by_sg: dict[tuple[int, str], list[tuple[int, int, int]]] = defaultdict(list)
    for season, gender, day, w, l in results:
        games_by_sg[(season, gender)].append((day, w, l))

    lookup: dict[tuple[int, str, str], str] = {}
    for (season, gender), games in games_by_sg.items():
        games.sort()
        n_playin = len(games) - 63
        if n_playin <= 0:
            continue
        playin_teams = set()
        for _, w, l in games[:n_playin]:
            playin_teams.add(w)
            playin_teams.add(l)

        # Find play-in seed slots: seeds with 'a' or 'b' suffix
        # Group by (region, seed_num) to find play-in pairs
        playin_pairs: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for seed_str, tid in seeds.items():
            s, g, seed = seed_str
            if s != season or g != gender:
                continue
            if len(seed) > 3:  # has a/b suffix
                region = seed[0]
                seed_num = seed[1:3]
                placeholder = f"{region}{int(seed_num)}"
                playin_pairs[placeholder].append((seed, tid))

        # For each placeholder, find which team won the play-in
        playin_winners = {w for _, w, _ in games[:n_playin]}
        for placeholder, pair in playin_pairs.items():
            for seed_str, tid in pair:
                if tid in playin_winners:
                    lookup[(season, gender, placeholder)] = team_names[tid]
                    break

    return lookup


def load_new_rows(lookup: dict[str, dict[str, int]]) -> list[dict]:
    """Load the new Elo probability tables (2024-2025)."""
    playin_lookup = build_playin_winner_lookup()
    files = [
        ("men_prob_table2024.csv", "mens", 2024),
        ("men_prob_table2025.csv", "mens", 2025),
        ("women_prob_table2024.csv", "womens", 2024),
        ("women_prob_table2025.csv", "womens", 2025),
    ]
    rows = []
    for fname, gender, season in files:
        with open(GOTO_DIR / fname, newline="") as fh:
            for row in csv.DictReader(fh):
                player = row["player"]
                # Resolve placeholder names (e.g. "W16") to actual team names
                if re.fullmatch(r"[WXYZ]\d+", player):
                    resolved = playin_lookup.get((season, gender, player))
                    if resolved:
                        player = resolved
                out = {
                    "Season": season,
                    "gender": gender,
                    "team_name": player,
                    "TeamID": resolve_team_id(player, gender, lookup),
                    "source": "elo_prob",
                    "rd1": row["rd1_win"],
                    "rd2": row["rd2_win"],
                    "rd3": row["rd3_win"],
                    "rd4": row["rd4_win"],
                    "rd5": row["rd5_win"],
                    "rd6": row["rd6_win"],
                }
                rows.append(out)
    return rows


def main():
    lookups = build_spelling_lookup()
    print(f"Loaded {len(lookups['mens'])} men's + {len(lookups['womens'])} women's spelling entries\n")

    rows_538 = load_538_rows(lookups)
    rows_new = load_new_rows(lookups)
    all_rows = rows_538 + rows_new

    # Report unresolved teams
    unresolved = [(r["Season"], r["gender"], r["team_name"]) for r in all_rows if r["TeamID"] is None]
    if unresolved:
        print(f"WARNING: {len(unresolved)} rows with unresolved TeamID:")
        for season, gender, name in sorted(set(unresolved)):
            print(f"  {season} {gender}: {name}")
        print()

    # Write output
    out_path = GOTO_DIR / "combined_forecasts.csv"
    fieldnames = ["Season", "gender", "team_name", "TeamID", "source"] + ROUND_COLS
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(all_rows)

    n_538 = len(rows_538)
    n_new = len(rows_new)
    print(f"538 rows:     {n_538}")
    print(f"New rows:     {n_new}")
    print(f"Total:        {len(all_rows)}")
    print(f"\nWrote to {out_path}")


if __name__ == "__main__":
    main()
