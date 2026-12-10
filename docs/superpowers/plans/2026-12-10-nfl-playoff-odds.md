# NFL Playoff Odds Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Before the NFL playoffs, the site shows each team's seed odds, playoff odds, the most likely bracket, and round and Super Bowl odds. It updates through week 18 and the playoffs without hand entry.

**Architecture:** Simulate the rest of the regular season from the unchanged game model (20,000 sims) and seed each conference with the NFL tiebreakers. Then play one reseeded bracket per sim. Real results from the nflverse schedule fix the games already played. The output goes into the public snapshot and is served at `GET /playoffs`. Sports_Predictor's Playoffs tab gains a seed-odds card, and its bracket view learns NFL halves (AFC left, NFC right) and not-yet-known games.

**Tech Stack:** Python 3.11, numpy, pandas, FastAPI, pytest (NFL_Predictor); React 19, Vite, vitest, Tailwind 4 (Sports_Predictor).

**Spec:** CFB_Predictor `docs/superpowers/specs/2026-12-09-playoffs-predictor-design.md`, section 4 (NFL seeding), with sections 2 (sites), 7 (markets) and 8 (view). This is plan 3 of 3. Plan 1 (CFP) is live; plan 2 (preregistered evaluation) is separate.

## Global Constraints

- Display only: the game model, its features and its training are unchanged. No model-change gate applies. Anything that alters the model's probabilities beyond the site and rest inputs goes through spec section 5.
- Regular season: 20,000 sims, `seed=0`; ties in simulated games are ignored (spec section 4).
- Seeds: four division winners are seeds 1-4, ranked by record; the three best other teams are seeds 5-7.
- Sites: the higher seed hosts through the conference championships; the Super Bowl is neutral. Neutral means the average of both orientations of the unchanged model, as for the CFP.
- Rest: a playoff game's rest runs from the team's previous game (week 18 or the previous round). Byes give the 1 seed the extra week.
- Win percentage counts a tie as half a win. Rank by percentage, never by wins: 2022 has a cancelled game (BUF-CIN).
- Kalshi is paper only: record prices next to ours, place no orders, and show "—" when a price is missing.
- UI follows the hub DESIGN-RULES: fits one 1440×900 screen; lists capped at 5 rows plus "Show all"; aggregate first; "—" for missing; no page-level horizontal scroll at 375px; no text under 12px (enforced by the repo's craft-floor test).
- Copy: "Playoff samples are small; one season can't show accuracy." (already on the page).
- Worktrees go in `/Users/sigey/Documents/Projects.nosync/_wt`. Pushing, merging and deploying each need Kevin's approval. Run the CodeRabbit gate before any merge, with no pipe.

## Review Focus

1. **Postseason rows in the schedule.** nflverse lists playoff games as weeks 19-22. They must never count toward the regular-season record, and once played they must fix that playoff game's winner. Test: a schedule with a played week-19 game gives identical seeding and forces that winner.
2. **Field set after week 18.** Once every regular-season game is played, all 20,000 sims share one seeding: the modal frequency is 100% and seed odds are 0 or 1. Test: a complete season gives one seeding with frequency 1.0.
3. **Real ties and the cancelled game (2022).** Win percentage, not wins, decides. Test: the real 2022 seeds reproduce exactly, KC (14-3) over BUF (13-3, 16 games) for the 1 seed.
4. **Three-team ties.** The division case (2023 AFC South: HOU, JAX and IND at 10-7) and the wild-card case (2023 AFC: PIT among the 10-7 teams). Test: the real 2023 seeds reproduce.
5. **Snapshot cost.** 20,000 Python-level seedings must finish inside the workflow. Test: time the full build once in Task 3 and record it. If it is over 5 minutes, drop to 10,000 sims and ledger a ruling.

---

## File structure

NFL_Predictor:
- Create `src/nfl_predictor/playoffs/__init__.py` (empty).
- Create `src/nfl_predictor/playoffs/seeding.py`: records and tiebreakers; conference seeds from a full season of results.
- Create `src/nfl_predictor/playoffs/simulate.py`: the season sim, the reseeded bracket, and the payload.
- Modify `src/nfl_predictor/api/routes.py`: the `/playoffs` route, `_get_playoffs_live`, and a rest override in `_predict_game_from_models`.
- Modify `src/nfl_predictor/public_snapshot.py`: the playoffs step.
- Modify `src/nfl_predictor/data/kalshi_lines.py`: `championship_prices`.
- Tests:
  - `tests/test_nfl_seeding.py`
  - `tests/test_nfl_playoff_sim.py`
  - `tests/test_playoffs_routes.py`
  - `tests/test_kalshi_lines.py` (add to it)
  - `tests/test_snapshot_shape_reconciliation.py` (offline builder entry)
- Fixtures:
  - `tests/fixtures/nfl_reg_2022_2024.csv`: columns season, week, home_team, away_team, home_score, away_score; generated once from `data/cache/schedules/{2022,2023,2024}.parquet`, weeks ≤ 22.
  - `tests/fixtures/nfl_divisions.csv`: team, conference, division for the 32 current teams.
- `docs/superpowers/specs/2026-12-09-playoffs-predictor-design.md`: pointer to the CFB copy (committed with this plan).

Sports_Predictor:
- Modify `src/types.ts`.
- Modify `src/pages/PlayoffsPage.tsx`.
- Modify `src/pages/PlayoffsPage.test.tsx`.
- Create `src/pages/__fixtures__/nfl2026.json`: a payload built in Task 3 from real data.

**Why not the CFP engine.** The spec planned one engine file copied into both repos. NFL seeding differs in every sim, and reseeding pairs teams by seed, not by a fixed tree. `bracket.py`'s static `W:` references can't express either. The NFL gets its own 40-line reseeded loop in `simulate.py`, and the CFB engine is unchanged. This is my call; it costs a second small engine.

---

### Task 1: Conference seeding with tiebreakers

**Files:**
- Create: `src/nfl_predictor/playoffs/__init__.py`
- Create: `src/nfl_predictor/playoffs/seeding.py`
- Test: `tests/test_nfl_seeding.py`
- Fixtures: `tests/fixtures/nfl_reg_2022_2024.csv`, `tests/fixtures/nfl_divisions.csv`

**Interfaces:**
- Produces `Game = tuple[str, str, int]`: (home, away, result), where the result is 1 for a home win, 0 for an away win and 2 for a tie. These are regular-season games only.
- Produces `seed_conferences(games: list[Game], meta: dict[str, tuple[str, str]], rng: np.random.Generator | None = None) -> dict[str, list[str]]`:
  - `meta` maps team to (conference, division).
  - The result is `{"AFC": [seed1..seed7], "NFC": [...]}`.
  - `rng` breaks the final coin flip; None means alphabetical, which keeps tests deterministic.

**Procedure** (spell it out in the module docstring). "Pct" means (W + ½T) / G.
1. **Division winners.** In each division, rank by pct and break ties with the division steps. The top team wins the division.
2. **Seeds 1-4.** Rank the four division winners by pct and break ties with the wild-card steps.
3. **Wild-card candidates.** Every non-winner is a candidate. When teams from the same division are tied, first keep only the one that ranks highest within its division by the division steps. Then rank by pct and the wild-card steps.
4. **Picking from a tied group** (both kinds): apply the steps in order. A step keeps only the teams with the best value.
   - If one team remains, it is picked.
   - If the group shrinks but more than one team remains, start again from step 1 with the smaller group.
   - After a team is picked, re-rank the rest from scratch. In a wild-card tie, this includes redoing the same-division filter.
5. **Division steps:**
   1. Head-to-head pct among the tied teams.
   2. Division pct.
   3. Pct in common games.
   4. Conference pct.
   5. Strength of victory.
   6. Strength of schedule.
   7. Coin flip.
6. **Wild-card steps:**
   1. Head-to-head. With 2 teams, use their pct against each other. With 3 or more, apply the sweep rule only: a team that beat every other tied team is picked, and a team that lost to every other is dropped. Otherwise the step does nothing.
   2. Conference pct.
   3. Pct in common games, applied only if each tied team played at least 4 common games.
   4. Strength of victory.
   5. Strength of schedule.
   6. Coin flip.
7. **Definitions:**
   - Strength of victory is the combined pct of the opponents a team beat.
   - Strength of schedule is the combined pct of all its opponents.
   - Both count every game, so an opponent played twice counts twice.
   - "Common games" means the games each tied team played against opponents all of them played.

- [ ] **Step 1: Generate the fixtures**

Run (one-off; commit the CSV outputs):
```bash
.venv/bin/python -c "import pandas as pd; pd.concat(pd.read_parquet(f'data/cache/schedules/{y}.parquet') for y in (2022,2023,2024))[['season','week','home_team','away_team','home_score','away_score']].to_csv('tests/fixtures/nfl_reg_2022_2024.csv', index=False)"
.venv/bin/python -c "import pandas as pd; from nfl_predictor.data.teams import fetch_team_conferences as f; d=f(); d[d.team.isin(set(pd.read_csv('tests/fixtures/nfl_reg_2022_2024.csv').home_team))].to_csv('tests/fixtures/nfl_divisions.csv', index=False)"
```
Expected: 816 or more rows, 2022 with 271 regular-season games and 2 ties; 32 teams in the divisions file.

- [ ] **Step 2: Write the failing tests**

```python
REAL = {  # cross-checked 2026-12-10 against each season's wild-card pairings (2v7, 3v6, 4v5 hosts) in the cache
    2022: {"AFC": ["KC", "BUF", "CIN", "JAX", "LAC", "BAL", "MIA"], "NFC": ["PHI", "SF", "MIN", "TB", "DAL", "NYG", "SEA"]},
    2023: {"AFC": ["BAL", "BUF", "KC", "HOU", "CLE", "MIA", "PIT"], "NFC": ["SF", "DAL", "DET", "TB", "PHI", "LA", "GB"]},
    2024: {"AFC": ["KC", "BUF", "BAL", "HOU", "LAC", "PIT", "DEN"], "NFC": ["DET", "PHI", "TB", "LA", "MIN", "WAS", "GB"]},
}

@pytest.mark.parametrize("season", [2022, 2023, 2024])
def test_real_seeds_reproduce(season):
    assert seed_conferences(reg_games(season), META) == REAL[season]

def test_tie_counts_half_and_pct_beats_wins():  # 2022: KC 14-3 is the 1 seed over BUF 13-3 in 16 games
    ...  # covered by 2022 above; add one 4-team synthetic division where 9-7-1 beats 9-8

def test_two_team_division_tie_goes_to_head_to_head(): ...
def test_three_team_wildcard_sweep_picks_the_sweeper(): ...
def test_three_team_wildcard_without_sweep_falls_to_conference_pct(): ...
def test_same_division_filter_before_wildcard_compare(): ...
def test_coin_flip_is_alphabetical_without_rng(): ...
```
`reg_games(season)` reads the fixture with `week <= 18` and converts to `Game` tuples. `META` comes from the divisions fixture. Each synthetic test builds the smallest game list that isolates its step, with assertions on the exact seed lists.

- [ ] **Step 3: Run to verify they fail**

Run: `.venv/bin/pytest tests/test_nfl_seeding.py -q`
Expected: FAIL (`ModuleNotFoundError: nfl_predictor.playoffs`).

- [ ] **Step 4: Implement `seed_conferences` in `seeding.py`**

Precompute once per call: per-team W/L/T overall, in division, in conference, and against each opponent; and each team's opponents and beaten opponents (with repeats). Every step is then a dictionary lookup. Keep it plain Python: it runs 20,000 times per snapshot, so no pandas in the hot path.

- [ ] **Step 5: Run to verify they pass**

Run: `.venv/bin/pytest tests/test_nfl_seeding.py -q`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/nfl_predictor/playoffs tests/test_nfl_seeding.py tests/fixtures/nfl_reg_2022_2024.csv tests/fixtures/nfl_divisions.csv
git commit -m "feat(playoffs): NFL conference seeding with tiebreakers"
```

---

### Task 2: Season sim and reseeded bracket

**Files:**
- Create: `src/nfl_predictor/playoffs/simulate.py`
- Test: `tests/test_nfl_playoff_sim.py`

**Interfaces:**
- Consumes `seed_conferences`, `Game` (Task 1).
- Produces `ROUNDS = {"1": "Wild card", "2": "Divisional", "3": "Conference", "4": "Super Bowl"}`.
- Produces `simulate_nfl(played: list[Game], remaining: list[tuple[str, str, float]], meta, p_win: Callable[[str, str, str, int], float], fixed: dict[frozenset[str], str], n_sims=20_000, seed=0) -> dict`:
  - `remaining` holds (home, away, P(home wins)).
  - `p_win(a, b, site, round)` gives P(a beats b), with `site` in {"a_home", "neutral"} (a is always the higher seed).
  - `fixed` maps a playoff pairing to the real winner.
  - Returns `{"teams": {team: {"seed_odds": {"1".."7": p}, "make_playoffs": p, "reach": {"1".."4": p}, "champion": p}}, "modal": {"AFC": [7 teams], "NFC": [...], "freq": p}}`.
  - `reach["1"]` is P(plays a wild-card game), so a 1 seed has 0 there and 1 in `reach["2"]`. This matches the CFP's "plays in round r".

**Bracket per conference** (one draw per season sim):
- Wild card: 2v7, 3v6, 4v5.
- Divisional: the 1 seed vs the lowest surviving seed; the other two play each other.
- Conference: the two survivors.
- Super Bowl: the two champions at a neutral site, with the AFC team as `a`.
- The higher seed is `a` and hosts.
- A pairing in `fixed` takes the real winner instead of a draw.

`p_win` calls are cached by (a, b, site, round) across sims.

- [ ] **Step 1: Write the failing tests**

```python
def test_complete_season_has_one_seeding():  # Review Focus 2
    out = simulate_nfl(reg_games(2024), [], META, lambda a, b, s, r: 0.6, {}, n_sims=2_000)
    assert out["modal"]["freq"] == 1.0 and out["modal"]["AFC"] == REAL[2024]["AFC"]
    assert all(set(t["seed_odds"].values()) <= {0.0, 1.0} for t in out["teams"].values())

def test_reseed_sends_one_seed_to_lowest_survivor():  # all road teams win the wild card round
    out = simulate_nfl(reg_games(2024), [], META, lambda a, b, s, r: 0.0 if r == 1 else 1.0, {}, n_sims=500)
    # 1 seed beats the 7 seed in the divisional round, so the 1 seed reaches round 3 every time; 2 seed never reaches round 2
    assert out["teams"]["KC"]["reach"]["3"] == 1.0 and out["teams"]["BUF"]["reach"]["2"] == 0.0

def test_fixed_result_overrides_draw():  # Review Focus 1
    fixed = {frozenset({"BUF", "DEN"}): "DEN"}
    out = simulate_nfl(reg_games(2024), [], META, lambda a, b, s, r: 0.9, fixed, n_sims=500)
    assert out["teams"]["BUF"]["reach"]["2"] == 0.0 and out["teams"]["DEN"]["reach"]["2"] == 1.0

def test_probabilities_add_up():
    out = simulate_nfl(reg_games(2024)[:-16], remaining_from(2024, 16, p=0.5), META, lambda *_: 0.55, {}, n_sims=4_000)
    t = out["teams"]
    assert abs(sum(v["champion"] for v in t.values()) - 1) < 1e-9
    assert abs(sum(v["make_playoffs"] for v in t.values()) - 14) < 1e-9
    for k in "1234567":
        assert abs(sum(v["seed_odds"][k] for v in t.values()) - 2) < 1e-9

def test_same_seed_reproduces(): ...  # two calls, equal outputs
```
`remaining_from(season, n, p)` turns the last n fixture games into `(home, away, p)` triples.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/pytest tests/test_nfl_playoff_sim.py -q`
Expected: FAIL (`ImportError`).

- [ ] **Step 3: Implement `simulate_nfl`**

1. Draw all remaining results at once: `rng.random((n_sims, len(remaining))) < p`.
2. Per sim, append the draws to `played` and call `seed_conferences(games, meta, rng)`.
3. Play the bracket.
4. Count seeds, reach and champions.
5. Use `collections.Counter` over the seed tuples for the modal seeding.

The modal "bracket" is the modal seeding: its wild-card matchups follow from it.

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/pytest tests/test_nfl_playoff_sim.py tests/test_nfl_seeding.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/nfl_predictor/playoffs/simulate.py tests/test_nfl_playoff_sim.py
git commit -m "feat(playoffs): NFL season sim and reseeded bracket"
```

---

### Task 3: Payload, route, snapshot, Kalshi

**Files:**
- Modify: `src/nfl_predictor/api/routes.py` (new route after `/standings`; `_predict_game_from_models` signature)
- Modify: `src/nfl_predictor/public_snapshot.py` (after the standings step; returned dict)
- Modify: `src/nfl_predictor/data/kalshi_lines.py`
- Test: `tests/test_playoffs_routes.py`, `tests/test_kalshi_lines.py`, `tests/test_snapshot_shape_reconciliation.py`

**Interfaces:**
- Consumes `simulate_nfl`, `ROUNDS` (Task 2).
- `_predict_game_from_models(..., rest_days: tuple[float | None, float | None] | None = None)`. When a value is not None it overrides `home_rest_days` / `away_rest_days` on the feature row before prediction. This matches CFB #75.
- `kalshi_lines.championship_prices(teams: list[str], session=None) -> dict[str, float]`:
  - Mid prices from the Super Bowl champion series.
  - Fails open to `{}`.
  - The builder confirms the series ticker with one live `GET /series/{ticker}` call before coding it (expected `KXSB`) and records it in a comment.
- Produces the payload consumed by Task 4. `PlayoffOdds` plus:
```json
{"sport": "nfl", "season": 2026, "n_sims": 20000, "rounds": {"1": "Wild card", "2": "Divisional", "3": "Conference", "4": "Super Bowl"},
 "field_set": false,
 "modal": {"AFC": ["..."], "NFC": ["..."], "freq": 0.12},
 "teams": [{"team": "KC", "conference": "AFC", "seed": 1, "seed_odds": {"1": 0.4, "...": 0}, "make_playoffs": 0.97,
            "reach": {"1": 0.6, "2": 0.8, "3": 0.5, "4": 0.3}, "champion": 0.18, "market_champion": 0.2}],
 "games": [{"id": "AFC-WC-2v7", "round": 1, "half": "AFC", "date": "2027-01-09", "site": "a_home", "bowl": null,
            "a": "BUF", "b": "DEN", "winner": null, "p_a_raw_a_home": 0.7, "p_a_raw_b_home": null, "p_a": 0.7, "market_p_a": null}],
 "generated_at": "...", "model_version": "..."}
```
- `seed` is the team's seed in the modal seeding, or null if it isn't in it. Teams are sorted by `champion`.
- `games` describes the modal bracket: the 6 wild-card games, 4 divisional, 2 conference and the Super Bowl.
  - A slot whose team is not yet known (it depends on results) is `null` for `a` and/or `b`, with `p_a` null.
  - Known pairings carry `p_a`, the model's P(a wins), and the Kalshi game price.
  - Once real playoff games exist in the schedule, their winners fill `winner` and the next round's slots.
- Dates come from the schedule's week 19-22 rows when present. Otherwise use 2027-01-09, 2027-01-16, 2027-01-24 and 2027-02-07; those are estimates.

- [ ] **Step 1: Write the failing tests**
  - `test_playoffs_route_serves_snapshot`
  - `test_public_mode_without_snapshot_payload_is_503_not_live`
  - `test_snapshot_keeps_previous_playoffs_on_failure`: same season and not `previous_predates_models`, matching how standings are carried.
  - `test_snapshot_drops_playoffs_after_retrain`
  - `test_rest_override_reaches_the_model`
  - `test_payload_shape`: a monkeypatched `_predict_game_from_models` returning 0.6. Asserts the keys above, 32 teams, 13 games, 1 game in round 4 with `site == "neutral"`, and an `a`/`b` of null only where the team isn't known yet.
  - `test_postseason_rows_are_not_regular_season`: Review Focus 1. A played week-19 row changes nothing but that game's winner.
  - `test_championship_prices_maps_teams` and `test_championship_prices_fails_open`, in `test_kalshi_lines.py`.

  Copy the shapes of the CFB tests in `CFB_Predictor/tests/test_playoffs_routes.py`. Add `"_get_playoffs_live": None` to OFFLINE_BUILDERS.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/pytest tests/test_playoffs_routes.py tests/test_kalshi_lines.py -q`
Expected: the new tests FAIL.

- [ ] **Step 3: Implement**

`GET /playoffs?season=` mirrors CFB `routes.get_playoffs`. In PUBLIC_MODE it serves the snapshot only: the payload, 404 when it is null, and 503 when it isn't built. Outside PUBLIC_MODE it calls `_get_playoffs_live(season)`.

`_get_playoffs_live(season)`:
1. Build the schedule as `_get_standings_live` does.
2. Split it into `played` (week ≤ 18 with a score), `remaining` (week ≤ 18 without one) and the postseason (week ≥ 19).
3. Predict each remaining game once, with the schedule's gameday. This is one call per game.
4. Build `fixed` from the played postseason rows.
5. Write `p_win` as `p_win(a, b, site, round)`:
   - Use the round's date.
   - Rest runs from the team's previous game: week 18's gameday for round 1. For later rounds it is the previous round's date, or week 18 plus a bye for the 1 seed in round 2.
   - For "neutral", average both orientations (spec section 2).
6. Call `simulate_nfl`, then assemble the payload above, adding Kalshi game prices for known pairings and `championship_prices`.

Snapshot: add a `print("Building playoff odds...")` step after standings. It uses the standings carry rule, so a retrain drops the old payload rather than republishing the previous model's odds.

- [ ] **Step 4: Run, then the real build once**

Run: `.venv/bin/pytest -q` (the whole suite; name any failure, and compare with `origin/main`).
Then: `time .venv/bin/python -c "from nfl_predictor.api import routes; import json; p = routes._get_playoffs_live(2026); json.dump(p, open('/tmp/nfl_playoffs.json','w'))"`
Expected:
- 32 teams and 13 games.
- Champion probabilities sum to 1, and `make_playoffs` sums to 14.
- Runtime is recorded in the ledger (Review Focus 5).
- Spot-check that the top seed-odds teams match today's standings leaders.

Copy the JSON to Sports_Predictor `src/pages/__fixtures__/nfl2026.json` for Task 4.

- [ ] **Step 5: Commit**

```bash
git add src/nfl_predictor/api/routes.py src/nfl_predictor/public_snapshot.py src/nfl_predictor/data/kalshi_lines.py tests/test_playoffs_routes.py tests/test_kalshi_lines.py tests/test_snapshot_shape_reconciliation.py
git commit -m "feat(playoffs): NFL playoff odds in snapshot and /playoffs"
```

---

### Task 4: Playoffs tab for the NFL (Sports_Predictor)

**Files:**
- Modify: `src/types.ts` (`PlayoffTeamOdds`, `PlayoffGame`, `PlayoffOdds`)
- Modify: `src/pages/PlayoffsPage.tsx`
- Test: `src/pages/PlayoffsPage.test.tsx`
- Fixture: `src/pages/__fixtures__/nfl2026.json` (from Task 3)

**Interfaces:**
- Consumes the Task 3 payload.
- Type changes, all optional so the CFP payload still type-checks:
  - `PlayoffTeamOdds` gains `conference?`, `seed_odds?: Record<string, number>` and `make_playoffs?`.
  - `PlayoffGame` gains `half?: string`, and `a`/`b` become `string | null`.
  - `PlayoffOdds` gains `field_set?: boolean` and `modal?: { AFC: string[]; NFC: string[]; freq: number }`.

**View:**
- **Seed odds card** (NFL only, while `field_set` is false; between title odds and the bracket):
  - One list per conference, side by side at `lg`, stacked below.
  - Top 5 by `make_playoffs`, with "Show all 16".
  - Each row shows the team, `make_playoffs`, and a 7-cell mini bar of `seed_odds`; a cell's opacity follows its probability, and its title reads "seed k: p".
- **Bracket for NFL:**
  - When games carry `half`, the halves come from `half` (AFC left, NFC right, the Super Bowl in the middle) instead of the final's `W:` references.
  - Columns go by round.
  - A null slot renders "TBD" in faint text.
  - The header shows "Most likely bracket · {freq}% of sims" while `field_set` is false.
- **Known matchups:** when both slots of a game are single known teams and `p_a` is set, the lines show `p_a` and `1 − p_a`, the model's odds for that matchup. Otherwise they keep the CFP rule (chance from today). This also holds for the CFP, where the two agree up to simulation noise.

- [ ] **Step 1: Write the failing tests** (with the `nfl2026` fixture)
  - `seed odds card lists top 5 per conference with Show all 16`
  - `seed bar cell titles read seed and probability`
  - `NFL bracket puts AFC left, Super Bowl middle, NFC right` (column order by `half`)
  - `unknown slot shows TBD`
  - `known matchup lines show p_a and its complement`
  - `field set hides the seed odds card`
  - The existing CFP tests stay green unchanged.

- [ ] **Step 2: Run to verify they fail**

Run: `npx vitest run src/pages/PlayoffsPage.test.tsx`
Expected: the new tests FAIL.

- [ ] **Step 3: Implement** in `PlayoffsPage.tsx`, reusing `odds()`, `TeamLogo` and `PEEK`.

- [ ] **Step 4: Verify**

Run: `npx vitest run && npm run build`
Expected: all pass, build OK.

Then check in the browser, using the stub API from plan 1 and the `nfl2026.json` payload:
- NFL tab at 1440×900: one screen, `document.documentElement.scrollHeight == 900`.
- NFL tab at 375px: `scrollWidth == 375`.
- CFB tab unchanged.

- [ ] **Step 5: Commit**

```bash
git add src/types.ts src/pages/PlayoffsPage.tsx src/pages/PlayoffsPage.test.tsx src/pages/__fixtures__/nfl2026.json
git commit -m "feat: NFL playoff odds on the Playoffs tab"
```

---

### Task 5: Ship (each step needs Kevin's yes)

- [ ] Push both branches, open the PRs, and run the CodeRabbit gate (`gm2.sh`, or the wait script plus `coderabbit.sh` with no pipe). Fix Critical and Major findings with tests first.
- [ ] Merge NFL_Predictor first, then Sports_Predictor.
- [ ] Run the snapshot workflow and watch it: `gh workflow run refresh-public-snapshot.yml -R Kevocado/NFL_Predictor` and `gh run watch --exit-status`. On a push failure, `gh run rerun`.
- [ ] Verify the chain:
  - `data/public_snapshot.json` on main has `playoffs` with 32 teams.
  - `curl https://sports.40-160-91-131.sslip.io/api/nfl/playoffs?season=2026` returns 200.
  - Screenshot the live NFL Playoffs tab.
- [ ] Operations note in the PR body: nothing is entered by hand. Results arrive with the nflverse schedule on the 3-hourly snapshot cron.
