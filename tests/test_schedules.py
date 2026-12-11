import pandas as pd
import pytest

from nfl_predictor.data import schedules


def _raw_schedule_frame():
    return pd.DataFrame(
        [
            {
                "game_id": "2025_01_KC_BAL", "season": 2025, "week": 1,
                "gameday": "2025-09-04", "gametime": "20:20", "home_team": "BAL", "away_team": "KC",
                "home_score": 27, "away_score": 20, "home_rest": 7, "away_rest": 7,
                "div_game": 0, "roof": "outdoors", "surface": "grass",
                "temp": 72.0, "wind": 5.0, "spread_line": -2.5, "total_line": 46.5,
            },
            {
                "game_id": "2025_01_PHI_GB", "season": 2025, "week": 1,
                "gameday": "2025-09-05", "gametime": "13:00", "home_team": "GB", "away_team": "PHI",
                "home_score": None, "away_score": None, "home_rest": 7, "away_rest": 7,
                "div_game": 0, "roof": "outdoors", "surface": "grass",
                "temp": None, "wind": None, "spread_line": 1.5, "total_line": 45.0,
            },
        ]
    )


def test_fetch_schedules_caches_per_season(monkeypatch, tmp_path):
    monkeypatch.setattr(schedules, "SCHEDULES_CACHE_DIR", tmp_path)
    calls = []

    def fake_import(years):
        calls.append(list(years))
        return _raw_schedule_frame()

    monkeypatch.setattr(schedules, "_import_schedules", fake_import)

    first = schedules.fetch_schedules([2025])
    second = schedules.fetch_schedules([2025])

    assert len(calls) == 1  # second call hit the cache, not the network
    assert len(first) == 2
    assert list(first.columns).__contains__("home_team")
    assert second.equals(first)


def test_fetch_schedules_combines_gameday_and_gametime_into_a_real_kickoff(monkeypatch, tmp_path):
    """nfl_data_py's own "gameday" is date-only (midnight) -- without
    combining it with "gametime", every game would show 12:00 AM."""
    monkeypatch.setattr(schedules, "SCHEDULES_CACHE_DIR", tmp_path)
    monkeypatch.setattr(schedules, "_import_schedules", lambda years: _raw_schedule_frame())

    games = schedules.fetch_schedules([2025])

    kickoff = games[games["game_id"] == "2025_01_KC_BAL"].iloc[0]["gameday"]
    # 20:20 America/New_York on 2025-09-04 (EDT, UTC-4) -> 2025-09-05 00:20 UTC.
    assert kickoff == pd.Timestamp("2025-09-05 00:20:00")


def test_load_training_data_drops_unplayed_games(monkeypatch, tmp_path):
    monkeypatch.setattr(schedules, "SCHEDULES_CACHE_DIR", tmp_path)
    monkeypatch.setattr(schedules, "_import_schedules", lambda years: _raw_schedule_frame())

    df = schedules.load_training_data([2025])

    assert len(df) == 1
    assert df.iloc[0]["game_id"] == "2025_01_KC_BAL"


def test_default_completed_seasons_excludes_current_season(monkeypatch):
    monkeypatch.setattr(schedules, "CURRENT_SEASON", 2026)
    seasons = schedules.default_completed_seasons(n=3)
    assert seasons == [2023, 2024, 2025]


def test_fetch_upcoming_games_filters_season_week(monkeypatch, tmp_path):
    monkeypatch.setattr(schedules, "SCHEDULES_CACHE_DIR", tmp_path)
    monkeypatch.setattr(schedules, "_import_schedules", lambda years: _raw_schedule_frame())

    upcoming = schedules.fetch_upcoming_games(2025, 1)

    assert list(upcoming["game_id"]) == ["2025_01_PHI_GB"]


def test_fetch_week_games_includes_finished_and_upcoming(monkeypatch, tmp_path):
    monkeypatch.setattr(schedules, "SCHEDULES_CACHE_DIR", tmp_path)
    monkeypatch.setattr(schedules, "_import_schedules", lambda years: _raw_schedule_frame())

    week_games = schedules.fetch_week_games(2025, 1)

    assert set(week_games["game_id"]) == {"2025_01_KC_BAL", "2025_01_PHI_GB"}


def test_fetch_schedules_date_only_fallback_is_eastern_midnight_in_utc(monkeypatch, tmp_path):
    """A row with no usable gametime keeps its ET date, stored like every other row as a UTC instant, so readers can
    always convert UTC -> ET without guessing which rows were parsed."""
    raw = _raw_schedule_frame()
    raw.loc[1, "gametime"] = "TBD"  # unparseable: hits the date-only fallback
    raw.loc[1, "gameday"] = "2025-09-05"
    monkeypatch.setattr(schedules, "SCHEDULES_CACHE_DIR", tmp_path)
    monkeypatch.setattr(schedules, "_import_schedules", lambda years: raw)
    games = schedules.fetch_schedules([2025])
    assert games[games["game_id"] == "2025_01_PHI_GB"].iloc[0]["gameday"] == pd.Timestamp("2025-09-05 04:00:00")


def test_fetch_schedules_ignores_pre_utc_fallback_cache(monkeypatch, tmp_path):
    """A cache written before every gameday was a UTC instant (`{season}.parquet`) may hold date-only rows as naive
    ET midnight, which readers would now shift a day back. Such files are never read: the season is refetched."""
    monkeypatch.setattr(schedules, "SCHEDULES_CACHE_DIR", tmp_path)
    stale = _raw_schedule_frame()[schedules.KEEP_COLUMNS].assign(gameday=pd.Timestamp("2025-09-05"))
    stale.to_parquet(tmp_path / "2025.parquet")
    calls = []
    monkeypatch.setattr(schedules, "_import_schedules", lambda years: calls.append(list(years)) or _raw_schedule_frame())

    schedules.fetch_schedules([2025])

    assert calls == [[2025]]
