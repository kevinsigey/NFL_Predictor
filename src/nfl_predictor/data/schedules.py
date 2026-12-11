"""schedules.py — game schedule and results, cache-or-fetch from nfl_data_py.

One parquet file per season under SCHEDULES_CACHE_DIR, mirroring the
per-season cache-or-fetch pattern PL_Predictor's data/football_data.py and
F1_Predictor's data/jolpica.py both use — a season's results never change
once played, so caching per-season is safe and avoids re-hitting nfl_data_py
on every call.
"""

from __future__ import annotations

import pandas as pd
from pathlib import Path

from ..config import CURRENT_SEASON, SCHEDULES_CACHE_DIR

KEEP_COLUMNS = [
    "game_id", "season", "week", "gameday", "home_team", "away_team",
    "home_score", "away_score", "home_rest", "away_rest", "div_game",
    "roof", "surface", "temp", "wind", "spread_line", "total_line",
]


# nfl_data_py's import_schedules reads http://www.habitatring.com/games.csv, which has returned 404 since
# 2026-11-28. nflverse publishes the same file as a release asset, so read it directly.
GAMES_CSV_URL = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"


def _import_schedules(years: list[int]) -> pd.DataFrame:
    """The nflverse games file filtered to `years`; one function so tests can monkeypatch it."""
    df = pd.read_csv(GAMES_CSV_URL)
    return df[df["season"].isin(list(years))]


def _season_cache_path(season: int) -> "Path":
    # ".v2": since 2026-12-10 every gameday, date-only fallback included, is a UTC instant. Older `{season}.parquet`
    # files may hold the fallback as naive ET midnight, which UTC->ET readers shift a day back, so they are never read.
    return SCHEDULES_CACHE_DIR / f"{season}.v2.parquet"


def fetch_schedules(seasons: list[int], force_refresh: bool = False) -> pd.DataFrame:
    """One row per game across every requested season. Seasons already
    cached on disk are read from cache; anything missing (or force_refresh)
    is fetched from nfl_data_py in one batched call, then split back out to
    per-season cache files."""
    frames = []
    missing = []
    for season in seasons:
        path = _season_cache_path(season)
        if not force_refresh and path.exists():
            frames.append(pd.read_parquet(path))
        else:
            missing.append(season)

    if missing:
        raw = _import_schedules(missing)
        fetched = raw[KEEP_COLUMNS].copy()
        # `stadium` is NOT in KEEP_COLUMNS (older fixtures and cached seasons lack it) but it IS what the kickoff
        # forecast keys on: the weekly schedule rows carried no stadium, so every game's lookup was `None` and the
        # games route attached no weather. nflverse publishes it, so keep it when the upstream frame has it.
        if "stadium" in raw.columns:
            fetched["stadium"] = raw["stadium"].values
        # nfl_data_py's own "gameday" column is date-only (midnight) -- the
        # actual kickoff time lives in the separate "gametime" column, in US
        # Eastern local time (nflverse convention). Combine them and convert
        # to UTC so the API always returns a real kickoff timestamp instead
        # of every game showing 12:00 AM.
        gametime = raw["gametime"] if "gametime" in raw.columns else pd.Series("00:00", index=raw.index)
        combined = pd.to_datetime(
            fetched["gameday"].astype(str) + " " + gametime.fillna("00:00"),
            errors="coerce",
        )
        localized = combined.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
        fetched["gameday"] = localized.dt.tz_convert("UTC").dt.tz_localize(None)
        # A row whose gametime failed to combine (rare -- malformed gametime)
        # still gets a usable date: ET midnight, stored as UTC like every other
        # row, so readers can always convert UTC -> ET.
        date_only = pd.to_datetime(raw["gameday"]).dt.tz_localize("America/New_York").dt.tz_convert("UTC").dt.tz_localize(None)
        fetched["gameday"] = fetched["gameday"].fillna(date_only)
        for season in missing:
            season_df = fetched[fetched["season"] == season].reset_index(drop=True)
            season_df.to_parquet(_season_cache_path(season))
            frames.append(pd.read_parquet(_season_cache_path(season)))

    if not frames:
        return pd.DataFrame(columns=KEEP_COLUMNS)
    return pd.concat(frames, ignore_index=True).sort_values(["season", "week", "gameday"]).reset_index(drop=True)


def default_completed_seasons(n: int = 8) -> list[int]:
    return list(range(CURRENT_SEASON - n, CURRENT_SEASON))


def load_training_data(seasons: list[int]) -> pd.DataFrame:
    """Only games with a final score — excludes future/postponed games from
    the same fetch_schedules() call."""
    df = fetch_schedules(seasons)
    return df[df["home_score"].notna() & df["away_score"].notna()].reset_index(drop=True)


def fetch_current_season_partial() -> pd.DataFrame:
    """Completed games so far in CURRENT_SEASON, refetched every call (no
    per-season cache for the still-in-progress season, since its cache file
    would go stale after every week's games)."""
    df = fetch_schedules([CURRENT_SEASON], force_refresh=True)
    return df[df["home_score"].notna() & df["away_score"].notna()].reset_index(drop=True)


def fetch_upcoming_games(season: int, week: int) -> pd.DataFrame:
    """Games in a given season/week that haven't been played yet."""
    df = fetch_schedules([season], force_refresh=(season == CURRENT_SEASON))
    week_df = df[df["week"] == week]
    return week_df[week_df["home_score"].isna()].reset_index(drop=True)


def fetch_week_games(season: int, week: int) -> pd.DataFrame:
    """Every game in a season/week, finished and upcoming together -- unlike
    fetch_upcoming_games, a game that has since been played still shows up
    here instead of silently vanishing from the week."""
    df = fetch_schedules([season], force_refresh=(season == CURRENT_SEASON))
    return df[df["week"] == week].reset_index(drop=True)
