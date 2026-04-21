# Feature Gap: Mike Kim's Gold Medal Solution vs Our Pipeline

Features Mike Kim uses that we **do not** currently have.

---

## 1. Opponent Box Score *Change* (medium difficulty)

**What it is:** Instead of raw opponent averages, Kim computes how opponents perform *relative to their own season average* when facing a given team. For each game, he calculates `opponent_stat - opponent_season_avg` for every box score stat, then averages these deltas per team.

**Why it matters:** Raw opponent averages are confounded by schedule strength — a team that plays weak opponents will have low opponent stats regardless of its defense. The change-based version isolates the team's actual defensive impact: "do opponents score *less than usual* against this team?"

**His columns:** `T1_opponent_Score_change`, `T1_opponent_FGM_change`, `T1_opponent_FGA_change`, etc. (one per box score stat).

**We have:** `avg_opp_*` (raw opponent averages only — no change/delta version).

---

## 2. Win Ratio Last 14 Days (`WinRatio14d`)

**What it is:** Win rate computed only from games played in the last ~14 days of the regular season (DayNum > 118).

**Why it matters:** Captures late-season form/momentum. A team that finishes the regular season on a hot streak may perform differently in the tournament than one that peaked early.

**We have:** Nothing — our `win_rate` / `avg_margin` features use the full season equally.

---

## 3. Away Win Percentage (`away_wins`)

**What it is:** Win percentage in away games only (where `WLoc = 'A'` for the team).

**Why it matters:** Tournament games are played at neutral sites, so home-court advantage disappears. A team's ability to win on the road is a better proxy for tournament performance than overall win rate, which is inflated by home wins.

**We have:** `avg_home_elo_gain` captures home-court Elo effect, but we don't have a standalone away win percentage.

---

## 4. Strength-of-Schedule Adjusted Win Rate (`awins`)

**What it is:** A two-pass adjusted win rate. First pass: compute each team's raw win rate. Second pass: for each win, credit the team with the *opponent's win rate* instead of a flat 1.0 (losses still count as 0). The result is higher for teams that beat strong opponents.

**Why it matters:** A 25-5 record against cupcakes is very different from 25-5 against ranked teams. This feature down-weights wins over weak teams and up-weights wins over strong ones.

**We have:** Nothing equivalent. Our Elo and GLM quality indirectly capture schedule strength, but we don't have an explicit SOS-adjusted win rate.

---

## 5. Laplace-Smoothed Head-to-Head Matchup (`laplace_matchup`)

**What it is:** For each specific (Season, TeamA, TeamB) pair, compute the regular-season head-to-head win percentage with Laplace smoothing (starts at [1,1] to default to 0.5 when they never played).

**Why it matters:** If two teams already played during the regular season, the outcome is highly informative. Laplace smoothing handles the common case where they haven't met (defaults to 0.5 = no information).

**We have:** Nothing — we don't use head-to-head regular season results at all.

---

## 6. Cross-Gender Auxiliary Model Predictions (`cb_preds1`, `cb_preds2`)

**What it is:** Train a NuSVC (classification) and KNN (regression) on box score features from *the other gender's* tournament data, then use predictions as features for the main model. Men's model predictions become features for women's games and vice versa.

**Why it matters:** Acts as a form of transfer learning / stacking. The cross-gender model captures general basketball patterns (e.g., "teams with this box score profile tend to win") without overfitting to the specific gender's tournament history.

**We have:** Nothing — we train men's and women's models independently with no cross-pollination.

---

## 7. Win-Only and Loss-Only GLM Quality (`win_quality`, `loss_quality`)

**What it is:** Kim fits the same `PointDiff ~ -1 + T1_TeamID + T2_TeamID` GLM, but on the *wins-only* subset of games. This yields separate coefficients for winners (T1 side) and losers (T2 side), giving `win_quality` and `loss_quality` per team.

**Why it matters:** A team that wins by large margins (high `win_quality`) but also loses by large margins (low `loss_quality`) is inconsistent. Separating the two provides a richer picture than the combined GLM quality alone.

**We have:** A single `quality` from the full-game GLM — no win/loss decomposition.

---

## Summary Table

| Feature | Kim | Us | Gap |
|---|---|---|---|
| Box score averages (own + opponent) | Yes | Yes | -- |
| Opponent box score *change* (vs their avg) | Yes | No | **Missing** |
| Seed + seed diff | Yes | Yes | -- |
| Elo | Yes | Yes | -- |
| GLM quality (full) | Yes | Yes | -- |
| GLM quality (win-only / loss-only) | Yes | No | **Missing** |
| Win ratio last 14 days | Yes | No | **Missing** |
| Away win percentage | Yes | No | **Missing** |
| SOS-adjusted win rate | Yes | No | **Missing** |
| Head-to-head matchup (Laplace) | Yes | No | **Missing** |
| Cross-gender model predictions | Yes | No | **Missing** |
| `men_women` flag | Yes | Yes | -- |
| Win/loss margins | No | Yes | We have extra |
