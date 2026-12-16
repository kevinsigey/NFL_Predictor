"""A player traded mid-season is projected for the team he is on NOW.

Measured 2026-12-16: the props route kept each player's FIRST 2026 row
(`drop_duplicates` on history in week order), so 32 of 50 QB/RB/WR/TE who had
changed teams were served under their old club (Cousins LV, not MIN). The team
now comes from nflverse's weekly roster for the week asked (latest published
week at or before it), else the player's last played team.
"""
from __future__ import annotations

import pandas as pd

from nfl_predictor.api import routes

SEASON, WEEK = 2026, 15
COUSINS, ALLEN, PURDY = "00-0029604", "00-0030279", "00-0037834"


def _history():
    rows = [(COUSINS, "Kirk Cousins", "QB", "LV", w) for w in range(1, 9)]
    rows += [(COUSINS, "Kirk Cousins", "QB", "MIN", w) for w in range(10, 15)]
    rows += [(ALLEN, "Keenan Allen", "WR", "IND", w) for w in range(1, 14)]  # traded, not yet played for SF
    rows += [(PURDY, "Brock Purdy", "QB", "SF", w) for w in range(1, 15)]
    return pd.DataFrame(rows, columns=["player_id", "player_name", "position", "recent_team", "week"]).assign(season=SEASON)


def _run(monkeypatch, roster):
    return _run_week(monkeypatch, roster, WEEK)


def _run_week(monkeypatch, roster, week):
    games = pd.DataFrame([{"home_team": "MIN", "away_team": "SF", "week": week}])
    monkeypatch.setattr(routes, "_load_models_cached", lambda: {"player_models": object()})
    monkeypatch.setattr(routes, "_load_player_history", lambda season: _history())
    monkeypatch.setattr(routes.schedules, "fetch_upcoming_games", lambda season, week: games)
    monkeypatch.setattr(routes.player_stats, "fetch_seasonal_roster", lambda season: pd.DataFrame(
        columns=["player_id", "player_name", "position", "recent_team"]))
    monkeypatch.setattr(routes.player_usage, "build_features_for_player", lambda *a, **k: pd.DataFrame({"x": [1]}))
    monkeypatch.setattr(routes.player_props, "predict_props", lambda m, f, position: {"anytime_td_prob": 0.3})
    monkeypatch.setattr(routes.depth_charts, "flags_for_season_week", lambda *a, **k: {})
    monkeypatch.setattr(routes, "_out_players_for", lambda *a, **k: [], raising=False)
    monkeypatch.setattr(routes.rosters, "fetch_weekly_rosters", roster)
    return {r["player_name"]: r["recent_team"] for r in routes._get_player_props_live(SEASON, week)}


def _roster(week):
    def fetch(season, max_age_seconds=None):
        return pd.DataFrame([
            {"gsis_id": COUSINS, "team": "LV", "week": 3, "status": "ACT", "full_name": "Kirk Cousins"},
            {"gsis_id": COUSINS, "team": "MIN", "week": week, "status": "ACT", "full_name": "Kirk Cousins"},
            {"gsis_id": ALLEN, "team": "SF", "week": week, "status": "ACT", "full_name": "Keenan Allen"},
            {"gsis_id": PURDY, "team": "SF", "week": week, "status": "ACT", "full_name": "Brock Purdy"},
        ])
    return fetch


def test_traded_players_take_this_weeks_roster_team(monkeypatch):
    assert _run(monkeypatch, _roster(WEEK)) == {"Kirk Cousins": "MIN", "Keenan Allen": "SF", "Brock Purdy": "SF"}


def test_latest_published_roster_week_is_used_when_this_week_is_not_out_yet(monkeypatch):
    assert _run(monkeypatch, _roster(WEEK - 1))["Keenan Allen"] == "SF"


def test_no_roster_falls_back_to_last_played_team(monkeypatch):
    def boom(season, max_age_seconds=None):
        raise OSError("nflverse down")
    # Allen's last played team (IND) is not on the slate, so he is not projected for anyone.
    assert _run(monkeypatch, boom) == {"Kirk Cousins": "MIN", "Brock Purdy": "SF"}


def test_a_player_released_in_an_earlier_week_is_not_projected_for_his_old_club(monkeypatch):
    def fetch(season, max_age_seconds=None):
        return pd.DataFrame([
            {"gsis_id": COUSINS, "team": "MIN", "week": 12, "status": "CUT", "full_name": "Kirk Cousins"},
            {"gsis_id": PURDY, "team": "SF", "week": WEEK, "status": "ACT", "full_name": "Brock Purdy"},
        ])
    assert _run(monkeypatch, fetch) == {"Brock Purdy": "SF"}


def test_a_past_week_rebuild_ignores_later_weeks(monkeypatch):
    # Projecting week 9 with no roster: Cousins' week-10+ MIN rows must not place him.
    def boom(season, max_age_seconds=None):
        raise OSError("down")
    out = _run_week(monkeypatch, boom, 9)
    assert "Kirk Cousins" not in out
