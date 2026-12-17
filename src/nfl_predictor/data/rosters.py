"""rosters.py -- nflverse weekly roster statuses, cache-or-fetch per season.

The weekly injury report lists only players on the practice report. A player on
injured reserve, PUP or a suspension, on the practice squad, or released is not
on it, so the Out gate never saw them: week 14 of 2026 served 152 prop rows for
such players (55 on reserve lists) and none of them played.

Read straight from the release URL: `nfl_data_py.import_weekly_rosters` points at
a path nflverse no longer serves (404).
"""

from __future__ import annotations

import pandas as pd

from ..config import ROSTERS_CACHE_DIR
from .injuries import _cache_is_fresh

URL = "https://github.com/nflverse/nflverse-data/releases/download/weekly_rosters/roster_weekly_{season}.parquet"
KEEP_COLUMNS = ["season", "week", "team", "gsis_id", "full_name", "position", "status"]


def fetch_weekly_rosters(season: int, max_age_seconds: float | None = None) -> pd.DataFrame:
    """One season's weekly rosters. Same cache rule as `injuries.fetch_injuries`:
    pass `max_age_seconds` for the current season, whose file grows every week."""
    path = ROSTERS_CACHE_DIR / f"{season}.parquet"
    if not _cache_is_fresh(path, max_age_seconds):
        frame = pd.read_parquet(URL.format(season=season), columns=KEEP_COLUMNS)
        frame.to_parquet(path)
    return pd.read_parquet(path)


ESPN_IDS_URL = "https://github.com/nflverse/nflverse-data/releases/download/rosters/roster_{season}.parquet"


def fetch_espn_ids(season: int, max_age_seconds: float | None = None) -> dict[str, str]:
    """gsis_id -> espn_id from nflverse's season roster (the weekly file's cache
    predates the column)."""
    path = ROSTERS_CACHE_DIR / f"espn_ids_{season}.parquet"
    if not _cache_is_fresh(path, max_age_seconds):
        pd.read_parquet(ESPN_IDS_URL.format(season=season), columns=["gsis_id", "espn_id"]).to_parquet(path)
    frame = pd.read_parquet(path).dropna()
    return dict(zip(frame["gsis_id"].astype(str), frame["espn_id"].astype(str).str.replace(r"\.0$", "", regex=True)))
