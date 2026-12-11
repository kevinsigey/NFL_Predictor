"""seeding.py — NFL conference seeds (1-7) from a full regular season, with the league's tiebreakers.

Procedure (spec section 4; "pct" is (W + ½T) / G, never raw wins, since seasons can have ties and cancelled games):

1. Division winners: rank each division by pct, breaking ties with the DIVISION steps.
2. Seeds 1-4: the four division winners ranked by pct, ties broken with the WILD-CARD steps.
3. Seeds 5-7: every other team ranked by pct with the WILD-CARD steps. Within a tied group, teams from the same
   division are first reduced to the one that ranks highest in its division (division steps).
4. Picking from a tied group: apply the steps in order, each keeping only the teams with the best value. One team
   left is picked. A smaller group of 2+ starts again from step 1. After a pick, the rest are re-ranked from scratch.

DIVISION steps: head-to-head pct among the tied teams, division pct, pct in common games, conference pct,
strength of victory, strength of schedule, coin flip.
WILD-CARD steps: head-to-head (2 teams: their pct against each other; 3+: sweep rule only — a team that beat every
other is picked, a team that lost to every other is dropped), conference pct, pct in common games (only if each
team played at least 4), strength of victory, strength of schedule, coin flip.

Strength of victory is the combined pct of the opponents a team beat; strength of schedule is the combined pct of
all its opponents; both count every game. "Common games" are games against opponents every tied team played
(the tied teams themselves excluded). The point-based steps are skipped: they almost never decide (spec call).

Plain Python on purpose: this runs once per season simulation (20,000 per snapshot), so no pandas in here.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

import numpy as np

#: (home, away, result): result 1 = home won, 0 = away won, 2 = tie. Regular-season games only.
Game = tuple[str, str, int]


class _Season:
    def __init__(self, games: list[Game], meta: dict[str, tuple[str, str]]):
        self.meta = meta
        self.rec: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # [points (win 1, tie ½), games]
        self.div: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.conf: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.vs: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
        self.opps: dict[str, list[str]] = defaultdict(list)
        self.beaten: dict[str, list[str]] = defaultdict(list)
        for home, away, result in games:
            pts = {home: 1.0 if result == 1 else 0.5 if result == 2 else 0.0}
            pts[away] = 1.0 - pts[home]
            same_conf = home in meta and away in meta and meta[home][0] == meta[away][0]
            same_div = same_conf and meta[home][1] == meta[away][1]
            for team, opp in ((home, away), (away, home)):
                p = pts[team]
                for book, on in ((self.rec, True), (self.conf, same_conf), (self.div, same_div)):
                    if on:
                        book[team][0] += p
                        book[team][1] += 1
                v = self.vs[team][opp]
                v[0] += p
                v[1] += 1
                self.opps[team].append(opp)
                if p == 1.0:
                    self.beaten[team].append(opp)

    def pct(self, team: str) -> float:
        pts, n = self.rec[team]
        return pts / n if n else 0.0

    def _combined(self, teams: list[str]) -> float:
        pts = sum(self.rec[t][0] for t in teams)
        n = sum(self.rec[t][1] for t in teams)
        return pts / n if n else 0.0

    # Each step returns {team: value} (higher is better) or None when it does not apply to this group.
    def h2h(self, group: list[str]) -> dict[str, float] | None:
        out = {}
        for t in group:
            pts = sum(self.vs[t][o][0] for o in group if o != t)
            n = sum(self.vs[t][o][1] for o in group if o != t)
            if not n:
                return None
            out[t] = pts / n
        return out

    def sweep(self, group: list[str]) -> dict[str, float] | None:
        if len(group) == 2:
            return self.h2h(group)

        def beat_all(t):
            return all(self.vs[t][o][1] and self.vs[t][o][0] == self.vs[t][o][1] for o in group if o != t)

        def lost_all(t):
            return all(self.vs[t][o][1] and self.vs[t][o][0] == 0 for o in group if o != t)

        sweeper = [t for t in group if beat_all(t)]
        if sweeper:
            return {t: 1.0 if t == sweeper[0] else 0.0 for t in group}
        swept = [t for t in group if lost_all(t)]
        if swept:
            return {t: 0.0 if t in swept else 1.0 for t in group}
        return None

    def _book(self, book, group):
        return {t: (book[t][0] / book[t][1] if book[t][1] else 0.0) for t in group}

    def division_pct(self, group):
        return self._book(self.div, group)

    def conference_pct(self, group):
        return self._book(self.conf, group)

    def _common(self, group: list[str], minimum: int) -> dict[str, float] | None:
        common = set.intersection(*(set(self.opps[t]) for t in group)) - set(group)
        if not common:
            return None
        out = {}
        for t in group:
            pts = sum(self.vs[t][o][0] for o in common)
            n = sum(self.vs[t][o][1] for o in common)
            if n < max(minimum, 1):
                return None
            out[t] = pts / n
        return out

    def common_div(self, group):
        return self._common(group, 1)

    def common_wc(self, group):
        return self._common(group, 4)

    def sov(self, group):
        return {t: self._combined(self.beaten[t]) for t in group}

    def sos(self, group):
        return {t: self._combined(self.opps[t]) for t in group}


def _pick(group: list[str], steps: list[Callable], flip: Callable[[list[str]], str], prefilter=None) -> str:
    if prefilter:
        group = prefilter(group)
    if len(group) == 1:
        return group[0]
    for step in steps:
        vals = step(group)
        if vals is None:
            continue
        best = max(round(v, 9) for v in vals.values())
        keep = [t for t in group if round(vals[t], 9) == best]
        if len(keep) == 1:
            return keep[0]
        if len(keep) < len(group):
            return _pick(keep, steps, flip, prefilter)
    return flip(group)


def _rank(teams: list[str], s: _Season, pick: Callable[[list[str]], str], limit: int) -> list[str]:
    left = list(teams)
    out: list[str] = []
    while left and len(out) < limit:
        best = max(round(s.pct(t), 9) for t in left)
        top = pick([t for t in left if round(s.pct(t), 9) == best])
        out.append(top)
        left.remove(top)
    return out


def seed_conferences(
    games: list[Game], meta: dict[str, tuple[str, str]], rng: np.random.Generator | None = None,
) -> dict[str, list[str]]:
    """{conference: [seed 1, ..., seed 7]} for every conference in `meta` with at least one team that played."""
    s = _Season(games, meta)

    def flip(group: list[str]) -> str:
        group = sorted(group)
        return group[int(rng.integers(len(group)))] if rng is not None else group[0]

    div_steps = [s.h2h, s.division_pct, s.common_div, s.conference_pct, s.sov, s.sos]
    wc_steps = [s.sweep, s.conference_pct, s.common_wc, s.sov, s.sos]

    def pick_div(group):
        return _pick(group, div_steps, flip)

    def same_division_first(group):
        by_div: dict[str, list[str]] = defaultdict(list)
        for t in group:
            by_div[meta[t][1]].append(t)
        return sorted(pick_div(ts) for ts in by_div.values()) if any(len(ts) > 1 for ts in by_div.values()) else group

    def pick_wc(group):
        return _pick(group, wc_steps, flip, same_division_first)

    played = {t for t in s.rec if t in meta}
    out: dict[str, list[str]] = {}
    for conf in sorted({meta[t][0] for t in played}):
        divisions: dict[str, list[str]] = defaultdict(list)
        for t in sorted(played):
            if meta[t][0] == conf:
                divisions[meta[t][1]].append(t)
        winners = [_rank(ts, s, pick_div, 1)[0] for ts in divisions.values()]
        others = [t for ts in divisions.values() for t in ts if t not in winners]
        out[conf] = _rank(winners, s, pick_wc, len(winners)) + _rank(others, s, pick_wc, 3)
    return out
