"""simulate.py — NFL playoff odds: the rest of the regular season, seeding, then one reseeded bracket per sim.

Each sim draws every remaining regular-season game from the model's P(home win) (ties ignored, spec section 4),
seeds both conferences with `seeding.seed_conferences`, then plays the bracket:

- Wild card: 2v7, 3v6, 4v5 (the 1 seed has a bye).
- Divisional: the 1 seed hosts the lowest surviving seed; the other two survivors play each other.
- Conference: the two survivors. The higher seed is always `a` and hosts.
- Super Bowl: the two champions at a neutral site, AFC as `a`.

A pairing in `fixed` (a real playoff result) takes the real winner instead of a draw.

Why not the CFP's `bracket.py`: seeding differs in every sim and reseeding pairs teams by seed, which that engine's
fixed `W:` tree can't express (plan 3's call).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable

import numpy as np

from .seeding import Game, seed_conferences

ROUNDS = {"1": "Wild card", "2": "Divisional", "3": "Conference", "4": "Super Bowl"}

#: p_win(a, b, site, round, a_rested) -> P(a beats b); site is "a_home" or "neutral". `a_rested` is True only for
#: the 1 seed in the divisional round (it skipped the wild-card round), so its rest runs from week 18.
PWin = Callable[[str, str, str, int, bool], float]


def simulate_nfl(
    played: list[Game],
    remaining: list[tuple[str, str, float]],
    meta: dict[str, tuple[str, str]],
    p_win: PWin,
    fixed: dict[frozenset[str], str],
    n_sims: int = 20_000,
    seed: int = 0,
) -> dict:
    """{"teams": {team: {seed_odds, make_playoffs, reach, champion}}, "modal": {"AFC": [...], "NFC": [...], "freq"}}.

    `reach[r]` is P(plays a game in round r), so a 1 seed has reach["1"] == 0 and reach["2"] == P(1 seed).
    """
    rng = np.random.default_rng(seed)
    draws = rng.random((n_sims, len(remaining))) < np.array([p for _, _, p in remaining]) if remaining else None
    teams = sorted({t for g in played for t in g[:2]} | {t for g in remaining for t in g[:2]})
    seed_n: dict[str, Counter] = defaultdict(Counter)
    reach: dict[str, Counter] = defaultdict(Counter)
    champ: Counter = Counter()
    modal: Counter = Counter()
    cache: dict[tuple, float] = {}

    def play(a: str, b: str, site: str, rnd: int, a_rested: bool = False) -> str:
        reach[a][rnd] += 1
        reach[b][rnd] += 1
        real = fixed.get(frozenset((a, b)))
        if real is not None:
            return real
        key = (a, b, site, rnd, a_rested)
        if key not in cache:
            cache[key] = float(p_win(*key))
        return a if rng.random() < cache[key] else b

    for i in range(n_sims):
        games = played + [(h, a, int(won)) for (h, a, _), won in zip(remaining, draws[i])] if remaining else played
        seeds = seed_conferences(games, meta, rng)
        modal[tuple((conf, tuple(s)) for conf, s in sorted(seeds.items()))] += 1
        champions = {}
        for conf, s in seeds.items():
            rank = {t: k for k, t in enumerate(s)}
            for k, t in enumerate(s):
                seed_n[t][k + 1] += 1
            alive = [s[0]] + [play(s[h], s[a], "a_home", 1) for h, a in ((1, 6), (2, 5), (3, 4))]
            alive.sort(key=rank.get)
            # alive[0] is always the 1 seed (bye), the only team in this round that didn't play the round before.
            alive = [play(alive[0], alive[3], "a_home", 2, a_rested=True), play(alive[1], alive[2], "a_home", 2)]
            alive.sort(key=rank.get)
            champions[conf] = play(alive[0], alive[1], "a_home", 3)
        champ[play(champions["AFC"], champions["NFC"], "neutral", 4)] += 1

    (best, count), = modal.most_common(1)
    out_teams = {
        t: {
            "seed_odds": {str(k): seed_n[t][k] / n_sims for k in range(1, 8)},
            "make_playoffs": sum(seed_n[t].values()) / n_sims,
            "reach": {r: reach[t][int(r)] / n_sims for r in ROUNDS},
            "champion": champ[t] / n_sims,
        }
        for t in teams
    }
    return {"teams": out_teams, "modal": {**{conf: list(s) for conf, s in best}, "freq": count / n_sims}}
