"""ESPN's current rosters overlay nflverse for this week and later (2026-12-17:
nflverse still had D.Singletary at NYG while ESPN had him on KC's practice squad,
M.Brown at PHI as a free agent, and missed five players ESPN listed Out)."""

import pandas as pd

from nfl_predictor.api import routes
from nfl_predictor.data import espn_rosters, rosters, schedules

ESPN = {"1": {"team": "KC", "injury": "", "status": "active"},
        "2": {"team": "NE", "injury": "Out", "status": "active", "name": "Drake Maye"},
        "3": {"team": "CHI", "injury": "Questionable", "status": "active"},
        "5": {"team": "NE", "injury": "", "status": "practice-squad"}}
IDS = {"g1": "1", "g2": "2", "g3": "3", "g4": "4", "g5": "5"}  # g4: on no ESPN roster


def _espn(monkeypatch, now_week=16):
    # The week's Thursday game is played; the rest of it and the next week are not.
    games = pd.DataFrame({"week": [now_week - 1, now_week, now_week, now_week + 1],
                          "home_score": [20.0, 24.0, None, None]})
    monkeypatch.setattr(schedules, "fetch_schedules", lambda seasons, force_refresh=False: games)
    routes._fresh_schedule.cache_clear()
    monkeypatch.setattr(rosters, "fetch_espn_ids", lambda season, max_age_seconds=None: IDS)
    monkeypatch.setattr(espn_rosters, "fetch_current", lambda max_age_seconds=1800: ESPN)


def test_espn_sets_the_club_and_drops_players_on_no_roster(monkeypatch):
    _espn(monkeypatch)
    teams = routes._current_teams(2026, 16)
    assert teams["g1"] == "KC" and teams["g4"] == ""


def test_espn_out_and_practice_squad_gate_and_questionable_does_not(monkeypatch):
    _espn(monkeypatch)
    gated = {e["player_id"]: e for e in routes._not_playing_for(2026, 16)}
    assert set(gated) == {"g2", "g5"} and gated["g2"]["source"] == "ESPN roster: Out"
    assert gated["g2"]["player_name"] == "Drake Maye" and gated["g5"]["player_name"] == "g5"
    assert gated["g5"]["source"] == "ESPN roster: practice squad"


def test_a_past_week_or_a_dead_espn_overlays_nothing(monkeypatch):
    _espn(monkeypatch, now_week=17)
    assert routes._current_teams(2026, 16) == {} and routes._not_playing_for(2026, 16) == []
    _espn(monkeypatch)
    assert routes._current_teams(2025, 16) == {}

    _espn(monkeypatch)

    def _boom(max_age_seconds=1800):
        raise OSError("403")

    monkeypatch.setattr(espn_rosters, "fetch_current", _boom)
    assert routes._current_teams(2026, 16) == {} and routes._not_playing_for(2026, 16) == []


def test_out_gates_only_the_live_week_but_ir_practice_squad_and_clubs_apply_later(monkeypatch):
    _espn(monkeypatch)
    monkeypatch.setitem(ESPN, "6", {"team": "NE", "injury": "Injured Reserve", "status": "active"})
    monkeypatch.setitem(IDS, "g6", "6")
    assert {e["player_id"] for e in routes._not_playing_for(2026, 17)} == {"g5", "g6"}
    assert "g6" in {e["player_id"] for e in routes._not_playing_for(2026, 16)}
    assert routes._current_teams(2026, 17)["g1"] == "KC"


def test_a_mostly_unmatched_id_map_overlays_nothing(monkeypatch):
    _espn(monkeypatch)
    monkeypatch.setattr(rosters, "fetch_espn_ids",
                        lambda season, max_age_seconds=None: {f"x{i}": f"9{i}" for i in range(10)} | IDS)
    assert routes._current_teams(2026, 16) == {} and routes._not_playing_for(2026, 16) == []


def test_a_club_with_an_empty_roster_fails_the_whole_fetch(monkeypatch, tmp_path):
    import importlib

    import pytest

    real = importlib.reload(espn_rosters)  # undo conftest's stub of fetch_current
    monkeypatch.setattr(real, "CACHE_PATH", tmp_path / "espn.json")
    monkeypatch.setattr(real, "_last_failure", 0.0)
    teams = {"sports": [{"leagues": [{"teams": [{"team": {"id": str(i), "abbreviation": f"T{i}"}} for i in range(32)]}]}]}
    full = {"athletes": [{"items": [{"id": f"{n}"} for n in range(50)]}]}

    def _get(url):
        if url == real.TEAMS_URL:
            return teams
        return {"athletes": []} if url.endswith("/7/roster") else full

    monkeypatch.setattr(real, "_get", _get)
    with pytest.raises(ValueError, match="T7 has 0"):
        real.fetch_current(max_age_seconds=0)
    assert not (tmp_path / "espn.json").exists()
    with pytest.raises(RuntimeError, match="failed recently"):
        real.fetch_current(max_age_seconds=0)
