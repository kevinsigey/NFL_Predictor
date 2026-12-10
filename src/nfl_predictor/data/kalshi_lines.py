"""Collect Kalshi's per-game NFL player-stat markets as a free, public record of what the market thought.

Kalshi lists a ladder of "Player: N+ stat" markets for each game (passing/rushing/receiving yards, receptions). Every rung is
a binary contract whose price is the market's probability that the player reaches N. Reading them needs no account, key or
credits. Snapshots taken before kickoff are the "lines" we had no historical source for; the same markets settle afterwards
with a yes/no `result`, so each snapshot is its own labelled outcome and needs no player_stats join to be scored.

`floor_strike` is the real threshold: "325+" has floor_strike 324.5, i.e. the over of a 324.5 line. Prices are dollars in
[0, 1] (0.62 = 62%). A missing or zero bid/ask means no quote, not a 0% market.
"""
from __future__ import annotations

import gzip
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"
#: Kalshi series ticker -> the stat it prices.
SERIES = {
    "KXNFLGAME": "moneyline",
    "KXNFLTOTAL": "total",
    "KXNFLSPREAD": "spread",
    "KXNFLPASSYDS": "passing_yards",
    "KXNFLRSHYDS": "rushing_yards",
    "KXNFLRECYDS": "receiving_yards",
    "KXNFLREC": "receptions",
}
LINES_DIR = Path("data/lines")
PAGE_LIMIT = 1000
SETTLED_LOOKBACK_DAYS = 4


def _dollars(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v


def normalize(market: dict, series: str, snapshot_ts: str) -> dict:
    """One flat row per market rung. Pure; the unit of everything downstream."""
    title = market.get("title") or ""
    # Moneyline rungs are "Philadelphia wins" / "Dallas wins"; totals are
    # "Full Game: over 69.5 points scored?"; spreads are "Cleveland wins by over 7.5 points?". None has a player, so player
    # stays None for both. The title is kept on the row so the hub can tell
    # which outcome a moneyline rung prices.
    player = title.split(":", 1)[0].strip() if ":" in title else None
    if SERIES.get(series) in ("moneyline", "total", "spread"):
        player = None
    return {
        "snapshot_ts": snapshot_ts,
        "series": series,
        "stat": SERIES.get(series),
        "ticker": market.get("ticker"),
        "event_ticker": market.get("event_ticker"),
        "player": player,
        "title": title,
        "line": _dollars(market.get("floor_strike")),
        "yes_bid": _dollars(market.get("yes_bid_dollars")),
        "yes_ask": _dollars(market.get("yes_ask_dollars")),
        "no_bid": _dollars(market.get("no_bid_dollars")),
        "no_ask": _dollars(market.get("no_ask_dollars")),
        "last": _dollars(market.get("last_price_dollars")),
        "volume": _dollars(market.get("volume_fp")),
        "open_interest": _dollars(market.get("open_interest_fp")),
        # Contracts resting at the best ask. Kalshi's NO ask is the YES bid seen
        # from the other side, so the NO ask's size is the YES bid size.
        "yes_ask_size": _dollars(market.get("yes_ask_size_fp")),
        "no_ask_size": _dollars(market.get("yes_bid_size_fp")),
        "status": market.get("status"),
        "result": market.get("result") or None,
        "settlement_value": market.get("expiration_value") or None,
        "occurrence": market.get("occurrence_datetime") or market.get("expected_expiration_time"),
        "close_time": market.get("close_time"),
    }


def _get(session, path: str, params: dict) -> dict:
    for attempt in range(4):
        r = session.get(f"{BASE_URL}{path}", params=params, timeout=30)
        if r.status_code == 429:  # public API rate limit: back off, never hammer
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Kalshi rate-limited {path} after retries")


def fetch_series(session, series: str, status: str, min_close_ts: int | None = None, max_close_ts: int | None = None) -> list[dict]:
    markets: list[dict] = []
    cursor = None
    while True:
        params = {"series_ticker": series, "status": status, "limit": PAGE_LIMIT}
        if min_close_ts is not None:
            params["min_close_ts"] = min_close_ts
        if max_close_ts is not None:
            params["max_close_ts"] = max_close_ts
        if cursor:
            params["cursor"] = cursor
        body = _get(session, "/markets", params)
        markets.extend(body.get("markets") or [])
        cursor = body.get("cursor")
        if not cursor:
            return markets


def collect(session=None, now: datetime | None = None) -> list[dict]:
    """Open markets (the pre-game lines) plus the last few days of settled ones (their outcomes)."""
    session = session or requests.Session()
    now = now or datetime.now(timezone.utc)
    ts = now.isoformat(timespec="seconds")
    since = int((now - timedelta(days=SETTLED_LOOKBACK_DAYS)).timestamp())
    rows: list[dict] = []
    for series in SERIES:
        for status, min_close in (("open", None), ("settled", since)):
            for m in fetch_series(session, series, status, min_close):
                rows.append(normalize(m, series, ts))
    return rows


def write_snapshot(rows: list[dict], out_dir: Path = LINES_DIR, now: datetime | None = None) -> Path | None:
    """Append to today's gzip JSONL file (one file per UTC day, so the repo grows by one small file a day)."""
    if not rows:
        return None
    now = now or datetime.now(timezone.utc)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"kalshi_nfl_lines_{now:%Y-%m-%d}.jsonl.gz"
    with gzip.open(path, "at", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return path


def main() -> int:
    rows = collect()
    path = write_snapshot(rows)
    open_rows = sum(1 for r in rows if r["status"] == "active")
    print(f"kalshi lines: {len(rows)} rows ({open_rows} open) -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------------------------------------------------
# Live ladders for the line checker: what Kalshi is pricing RIGHT NOW, matched to our players.
# ---------------------------------------------------------------------------------------------------------------------
import re
import threading

LADDER_TTL_SECONDS = 600
#: Kalshi's team codes that differ from nflverse's (ours: JAX, LA, WAS).
TEAM_ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}
_TEAM_CODES = sorted(
    ["ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAC", "JAX", "KC",
     "LAC", "LAR", "LA", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS", "WSH"],
    key=len, reverse=True)
_ladder_lock = threading.Lock()
_ladder_cache: tuple[float, dict] | None = None


def parse_player_token(ticker: str, event_ticker: str) -> dict | None:
    """('KXNFLPASSYDS-26OCT18CARPHI-PHIJHURTS1-325', 'KXNFLPASSYDS-26OCT18CARPHI') -> team PHI, initial J, last HURTS.

    The player segment is TEAM + first initial + LASTNAME + jersey. The two teams in the event segment are glued together
    ('CARPHI'), so the player's team is the longest known code that starts the token AND occurs in that glued string.
    """
    try:
        parts = ticker.split("-")
        player_segment = parts[2]
        glued = event_ticker.split("-")[1][7:]          # '26OCT18' + teams
    except IndexError:
        return None
    team = next((code for code in _TEAM_CODES if player_segment.startswith(code) and code in glued), None)
    if team is None:
        return None
    m = re.match(r"([A-Z])([A-Z]+?)(\d+)$", player_segment[len(team):])
    if not m:
        return None
    return {"team": TEAM_ALIAS.get(team, team), "initial": m.group(1), "last": m.group(2)}


def implied_probability(row: dict) -> float | None:
    """Kalshi's price for 'reaches N+' as a probability: the bid/ask midpoint, else the last trade. None = no quote."""
    bid, ask = row.get("yes_bid"), row.get("yes_ask")
    if bid is not None and ask is not None and ask > 0 and bid >= 0 and ask >= bid:
        return round((bid + ask) / 2, 4)
    last = row.get("last")
    return last if last else None


def build_ladders(rows: list[dict]) -> list[dict]:
    """Group open rungs by (team, initial, last, stat). `line` is the real threshold (324.5 for '325+')."""
    grouped: dict[tuple, dict] = {}
    for r in rows:
        if r.get("status") not in ("active", "open") or r.get("line") is None or r.get("stat") is None:
            continue
        who = parse_player_token(r.get("ticker") or "", r.get("event_ticker") or "")
        p = implied_probability(r)
        if who is None or p is None:
            continue
        key = (who["team"], who["initial"], who["last"], r["stat"])
        entry = grouped.setdefault(key, {**who, "stat": r["stat"], "player": r.get("player"), "rungs": []})
        entry["rungs"].append({"line": r["line"], "p_over": p, "volume": r.get("volume")})
    out = list(grouped.values())
    for e in out:
        e["rungs"].sort(key=lambda x: x["line"])
    return out


#: Where the last good ladders payload is persisted between processes.
#: CACHE_DIR is the one directory on a persistent volume (see config.py) and
#: this app scales to zero between requests, so the in-process cache alone
#: left most requests paying the upstream scan on a cold process. The file is
#: the warm start every process reads before it fetches anything.
from ..config import CACHE_DIR

LADDER_CACHE_PATH = CACHE_DIR / "kalshi_ladders.json"
#: The serving fetch only wants the current week's games. Open markets
#: closing further out than this are a later week's openers, and paging
#: through all of them on a request is what made the unbounded scan slow.
LADDER_CLOSE_WINDOW_DAYS = 9


def _fetch_ladders(session, now: float) -> dict:
    """One bounded upstream scan: open markets in every series, but only
    those closing inside the current week's window."""
    ts = datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds")
    max_close_ts = int(now + LADDER_CLOSE_WINDOW_DAYS * 86400)
    rows = []
    for series in SERIES:
        rows += [normalize(m, series, ts) for m in fetch_series(session, series, "open", max_close_ts=max_close_ts)]
    return {"fetched_at": ts, "lines": build_ladders(rows)}


def _read_disk_cache(now: float) -> tuple[float, dict] | None:
    try:
        data = json.loads(LADDER_CACHE_PATH.read_text())
        fetched = datetime.fromisoformat(data["fetched_at"]).timestamp()
        # An entry stamped in the future is a clock-skewed or corrupt write,
        # not a warm start: never serve it. (60s of slack for ordinary skew.)
        if fetched > now + 60:
            return None
        if isinstance(data.get("lines"), list):
            return fetched, data
    except Exception:  # noqa: BLE001 - a corrupt or absent file is just a cold cache
        pass
    return None


def _write_disk_cache(data: dict) -> None:
    try:
        LADDER_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = LADDER_CACHE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(LADDER_CACHE_PATH)
    except Exception:  # noqa: BLE001 - persistence is a warm start, never a failure mode
        pass


def current_ladders(session=None, now: float | None = None) -> dict:
    """Cached for LADDER_TTL_SECONDS so a busy page costs Kalshi one fetch per ten minutes. Any failure serves the last
    good value (or an empty list): a missing market comparison must never break the line checker.

    The cache is three layers, warmest first: this process's memory, the
    on-disk copy under CACHE_DIR (shared across the app's scale-to-zero
    processes), and only then a bounded upstream fetch, whose result is
    written back through both layers."""
    import time as _time
    global _ladder_cache
    now = _time.time() if now is None else now
    with _ladder_lock:
        if _ladder_cache and now - _ladder_cache[0] < LADDER_TTL_SECONDS:
            return _ladder_cache[1]
        if _ladder_cache is None:
            disk = _read_disk_cache(now)
            if disk is not None:
                _ladder_cache = disk
                if now - disk[0] < LADDER_TTL_SECONDS:
                    return disk[1]
        try:
            data = _fetch_ladders(session or requests.Session(), now)
        except Exception:  # noqa: BLE001 - enhancement; stale or empty beats an error page
            return _ladder_cache[1] if _ladder_cache else {"fetched_at": None, "lines": []}
        _ladder_cache = (now, data)
        _write_disk_cache(data)
        return data


# ---------------------------------------------------------------------------------------------------------------------
# The game-winner market as a win probability for one game, from the committed snapshots (never the live API).
# ---------------------------------------------------------------------------------------------------------------------
from functools import lru_cache
from zoneinfo import ZoneInfo


def _split_matchup(glued: str) -> tuple[str, str] | None:
    """'CINWAS' -> ('CIN', 'WAS'), in nflverse codes. Matches the two-team split only; anything else is no match."""
    for i in (2, 3, 4):
        a, b = glued[:i], glued[i:]
        if a in _TEAM_CODES and b in _TEAM_CODES:
            return TEAM_ALIAS.get(a, a), TEAM_ALIAS.get(b, b)
    return None


#: Same cut-off as NBA_Predictor's moneyline: a quote wider than this is not a price.
MAX_SPREAD = 0.08


def _mid(row: dict) -> float | None:
    bid, ask = row.get("yes_bid"), row.get("yes_ask")
    if not bid or not ask or ask < bid or ask - bid > MAX_SPREAD:
        return None
    return (bid + ask) / 2


@lru_cache(maxsize=4)
def _moneyline_snapshots(lines_dir: str, newest_mtime: float) -> dict:
    """{(ET date 'YYMMDD', frozenset({team, team})): [(snapshot_ts, {team: yes-price probability})]}, oldest first."""
    out: dict = {}
    for path in sorted(Path(lines_dir).glob("kalshi_nfl_lines_*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if "KXNFLGAME" not in line:
                    continue
                r = json.loads(line)
                if r.get("series") != "KXNFLGAME":
                    continue
                parts = (r.get("ticker") or "").split("-")
                if len(parts) != 3 or len(parts[1]) < 8:
                    continue
                teams = _split_matchup(parts[1][7:])
                side = TEAM_ALIAS.get(parts[2], parts[2])
                p = _mid(r)
                if teams is None or side not in teams or p is None:
                    continue
                snaps = out.setdefault((parts[1][:7], frozenset(teams)), {})
                snaps.setdefault(r["snapshot_ts"], {})[side] = p
    return {k: sorted(v.items()) for k, v in out.items()}


def game_win_probability(home: str, away: str, kickoff_utc: str, lines_dir: Path = LINES_DIR) -> float | None:
    """The market's home win probability from the latest snapshot taken BEFORE kickoff, or None (never defaulted).

    Matched by the event ticker's ET game date plus both teams. Both sides priced: each side's yes mid (spread <= MAX_SPREAD, no
    last-trade fallback), normalised to sum to 1. One side priced: that side's price, the other as its complement.
    """
    kick = datetime.fromisoformat(kickoff_utc.replace("Z", "+00:00"))
    if kick.tzinfo is None:
        kick = kick.replace(tzinfo=timezone.utc)
    key = (kick.astimezone(ZoneInfo("America/New_York")).strftime("%y%b%d").upper(), frozenset({home, away}))
    files = list(Path(lines_dir).glob("kalshi_nfl_lines_*.jsonl.gz"))
    snaps = _moneyline_snapshots(str(lines_dir), max((f.stat().st_mtime for f in files), default=0.0)).get(key, [])
    for ts, prices in reversed(snaps):
        if datetime.fromisoformat(ts) < kick:
            h, a = prices.get(home), prices.get(away)
            if h is not None and a is not None and h + a > 0:
                return round(h / (h + a), 4)
            if h is not None:
                return h
            if a is not None:
                return round(1 - a, 4)
    return None


#: Kalshi's Super Bowl champion series (checked live 2026-12-10: one market per team, e.g. KXSB-27-SF).
CHAMPION_SERIES = "KXSB"


def championship_prices(teams: list[str], session=None) -> dict[str, float]:
    """{nflverse team: mid price of its open Super Bowl market}, for `teams` only. The team is the ticker's last
    token (Kalshi codes mapped through TEAM_ALIAS). No quote, no bid, or a quote wider than MAX_SPREAD leaves the team
    out (never 0). Any fetch failure returns {}: market prices are context, never a blocker."""
    import logging

    try:
        markets = fetch_series(session or requests.Session(), CHAMPION_SERIES, "open")
    except Exception as exc:  # noqa: BLE001 -- fail-open by design
        logging.getLogger(__name__).info("Kalshi champion prices skipped: %s", exc)
        return {}
    wanted = set(teams)
    out: dict[str, float] = {}
    for m in markets:
        code = (m.get("ticker") or "").rsplit("-", 1)[-1]
        team = TEAM_ALIAS.get(code, code)
        mid = _mid({"yes_bid": _dollars(m.get("yes_bid_dollars")), "yes_ask": _dollars(m.get("yes_ask_dollars"))})
        if team in wanted and mid is not None:
            out[team] = round(mid, 4)
    return out
