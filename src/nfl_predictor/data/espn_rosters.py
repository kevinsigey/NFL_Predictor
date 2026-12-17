"""espn_rosters.py -- every club's roster as ESPN has it right now.

nflverse's weekly roster is the season's record, but it lags: on 2026-12-17
(week 15's Thursday) it still had D.Singletary at NYG and T.Arkin at GB after
ESPN had both on practice squads (KC, NE), M.Brown at PHI as a free agent, and
its injury report missed five starters ESPN listed Out.
ESPN's team rosters move the day a transaction or report lands. The VPS gets
403 from ESPN, which is fine: callers fail open, and the public snapshot is
built in CI, where ESPN answers.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request

from ..config import CACHE_DIR
from .injuries import _cache_is_fresh

TEAMS_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams"
ROSTER_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{id}/roster"
# ESPN's abbreviations where nflverse (the site's) differ.
TEAM_ALIASES = {"WSH": "WAS", "LAR": "LA"}
CACHE_PATH = CACHE_DIR / "espn_rosters.json"
# A club roster runs ~53 active plus ~17 practice squad; fewer means ESPN sent
# a broken or empty page, which would read as "everyone released".
MIN_PER_CLUB = 40
_last_failure = 0.0
FAILURE_BACKOFF_SECONDS = 600


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.load(resp)


def fetch_current(max_age_seconds: float = 1800) -> dict[str, dict]:
    """espn_id -> {"team": club, "injury": ESPN injury status or "", "status":
    roster status, e.g. "active" or "practice-squad", "name": display name}.

    Raises unless every club's roster arrived: a partial league would read as
    "not on any roster" for the missing clubs' players.
    """
    global _last_failure
    if _cache_is_fresh(CACHE_PATH, max_age_seconds):
        return json.loads(CACHE_PATH.read_text())
    if time.time() - _last_failure < FAILURE_BACKOFF_SECONDS:
        raise RuntimeError("ESPN rosters failed recently; not retrying yet")
    try:
        players = _fetch_all()
    except Exception:
        _last_failure = time.time()
        raise
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(players))
    os.replace(tmp, CACHE_PATH)
    return players


def _fetch_all() -> dict[str, dict]:
    teams = [t["team"] for t in _get(TEAMS_URL)["sports"][0]["leagues"][0]["teams"]]
    if len(teams) != 32:
        raise ValueError(f"ESPN listed {len(teams)} clubs, not 32")
    players: dict[str, dict] = {}
    for team in teams:
        club = TEAM_ALIASES.get(team["abbreviation"], team["abbreviation"])
        count = 0
        for group in _get(ROSTER_URL.format(id=team["id"])).get("athletes", []):
            for athlete in group.get("items", []):
                injury = (athlete.get("injuries") or [{}])[0].get("status", "") or ""
                status = (athlete.get("status") or {}).get("type", "") or ""
                players[str(athlete["id"])] = {"team": club, "injury": injury, "status": status,
                                              "name": athlete.get("displayName", "")}
                count += 1
        if count < MIN_PER_CLUB:
            raise ValueError(f"ESPN roster for {club} has {count} players; refusing a partial league")
    return players
