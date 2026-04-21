# Feature Reference

All features are computed per `(Season, TeamID)` by `features/engineer.py`.
When building a matchup model, features are joined twice — once for each team in the game — and prefixed with `T1_` / `T2_` accordingly.

---

## Naming convention

| Pattern | Meaning |
|---|---|
| `avg_<stat>` | Team's own regular-season average (per 40 min) |
| `avg_opp_<stat>` | Average of opponents' stats when facing this team |
| `avg_margin` | Average point differential (own score − opponent score) |
| `elo` | End-of-regular-season Elo rating |
| `quality` | GLM-derived strength coefficient |

All names are lowercase snake_case.

---

## Meta

| Column | Type | Description |
|---|---|---|
| `seed` | int | Tournament seed number (1 = top seed, 16 = lowest) |
| `men_women` | int | 1 = men's team, 0 = women's team |

---

## Regular-season box score averages — own stats

Stats are normalized to a 40-minute baseline so overtime games are comparable to regulation games.

| Column | Description |
|---|---|
| `avg_score` | Points scored |
| `avg_fgm` | Field goals made |
| `avg_fga` | Field goals attempted |
| `avg_fg3m` | 3-point field goals made |
| `avg_fg3a` | 3-point field goals attempted |
| `avg_ftm` | Free throws made |
| `avg_fta` | Free throws attempted |
| `avg_oreb` | Offensive rebounds |
| `avg_dreb` | Defensive rebounds |
| `avg_ast` | Assists |
| `avg_tov` | Turnovers |
| `avg_stl` | Steals |
| `avg_blk` | Blocks |
| `avg_pf` | Personal fouls committed |

---

## Regular-season box score averages — opponent stats

The same 14 statistics, measured for the opponents this team faced. These act as a proxy for schedule strength and defensive impact.

| Column | Description |
|---|---|
| `avg_opp_score` | Opponent points scored |
| `avg_opp_fgm` | Opponent field goals made |
| `avg_opp_fga` | Opponent field goals attempted |
| `avg_opp_fg3m` | Opponent 3-point field goals made |
| `avg_opp_fg3a` | Opponent 3-point field goals attempted |
| `avg_opp_ftm` | Opponent free throws made |
| `avg_opp_fta` | Opponent free throws attempted |
| `avg_opp_oreb` | Opponent offensive rebounds |
| `avg_opp_dreb` | Opponent defensive rebounds |
| `avg_opp_ast` | Opponent assists |
| `avg_opp_tov` | Opponent turnovers |
| `avg_opp_stl` | Opponent steals |
| `avg_opp_blk` | Opponent blocks |
| `avg_opp_pf` | Opponent personal fouls |

---

## Composite features

| Column | Description | Notes |
|---|---|---|
| `avg_margin` | Mean point differential across regular-season games | Positive = team wins by a lot; negative = tends to lose |
| `elo` | End-of-regular-season Elo rating | Starts at 1000 each season (no carry-over); K=100, width=400 |
| `quality` | GLM team strength coefficient | Fitted from `PointDiff ~ -1 + T1_TeamID + T2_TeamID`; adjusts for opponent strength in a single pass |
| `conf_quality` | GLM conference strength coefficient | Fitted from `PointDiff ~ -1 + T1_Conf + T2_Conf` on all regular-season games; captures strength of a team's conference via cross-conference play |

---

## Source data

| File | Coverage |
|---|---|
| `MRegularSeasonDetailedResults.csv` | Men's regular season, 2003–present |
| `WRegularSeasonDetailedResults.csv` | Women's regular season, 2010–present |
| `MNCAATourneySeeds.csv` / `WNCAATourneySeeds.csv` | Tournament seeds |
