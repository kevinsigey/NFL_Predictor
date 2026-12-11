import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_nfl_seeding import FIX, REAL

from nfl_predictor import public_snapshot as ps
from nfl_predictor.api import routes
from nfl_predictor.api.main import app

PAYLOAD = {"sport": "nfl", "season": 2026, "teams": [{"team": "KC"}], "games": []}


def test_playoffs_route_serves_snapshot(monkeypatch):
    monkeypatch.setattr(routes, "PUBLIC_MODE", True)
    monkeypatch.setattr(routes, "_public_snapshot", lambda: {"season": 2026, "playoffs": PAYLOAD})
    monkeypatch.setattr(routes, "_get_playoffs_live", lambda s: (_ for _ in ()).throw(AssertionError("live")))
    r = TestClient(app).get("/api/playoffs?season=2026")
    assert r.status_code == 200 and r.json() == PAYLOAD


def test_public_mode_without_snapshot_payload_is_503_not_live(monkeypatch):
    monkeypatch.setattr(routes, "PUBLIC_MODE", True)
    monkeypatch.setattr(routes, "_public_snapshot", lambda: {"season": 2026})
    monkeypatch.setattr(routes, "_get_playoffs_live", lambda s: (_ for _ in ()).throw(AssertionError("live")))
    assert TestClient(app).get("/api/playoffs?season=2026").status_code == 503


def test_public_mode_null_payload_is_404(monkeypatch):
    monkeypatch.setattr(routes, "PUBLIC_MODE", True)
    monkeypatch.setattr(routes, "_public_snapshot", lambda: {"season": 2026, "playoffs": None})
    assert TestClient(app).get("/api/playoffs?season=2026").status_code == 404


def test_snapshot_keeps_previous_playoffs_on_failure(monkeypatch):
    def boom(season):
        raise RuntimeError("nflverse down")

    monkeypatch.setattr(ps.routes, "_get_playoffs_live", boom)
    previous = {"season": 2026, "playoffs": PAYLOAD}
    assert ps._build_playoffs(2026, previous, previous_predates_models=False) == PAYLOAD
    assert ps._build_playoffs(2026, {"season": 2025, "playoffs": PAYLOAD}, previous_predates_models=False) is None


def test_snapshot_drops_playoffs_after_retrain(monkeypatch):
    monkeypatch.setattr(ps.routes, "_get_playoffs_live", lambda s: (_ for _ in ()).throw(RuntimeError("down")))
    assert ps._build_playoffs(2026, {"season": 2026, "playoffs": PAYLOAD}, previous_predates_models=True) is None


def test_rest_override_reaches_the_model(monkeypatch):
    row = pd.Series({"rating_diff": 0.0, "home_rest_days": 27.0, "away_rest_days": 20.0})
    monkeypatch.setattr(routes.feature_build, "build_features_for_game", lambda *a, **k: row.copy())
    got = {}
    monkeypatch.setattr(routes.game_outcome, "predict_margin_elo", lambda p, d, hr, ar: got.update(h=hr, a=ar) or 0.0)
    monkeypatch.setattr(routes.config, "NFL_MARGIN_PMF", False)
    monkeypatch.setattr(routes.config, "NFL_MONEYLINE_CALIBRATOR", "off")
    total = type("M", (), {"predict": lambda self, X: [44.0]})()
    models = {"chosen_candidate": "elo", "feature_cols": [], "sigma": 13.0, "total_sigma": 10.0, "total_model": total}
    routes._predict_game_from_models(models, "KC", "DEN", pd.DataFrame(), gameday="2027-01-16", rest_days=(None, 7))
    assert got == {"h": 27.0, "a": 7}  # None keeps the history-based value


# --- _get_playoffs_live on the real 2024 schedule, model stubbed ------------------------------------------------- #

def schedule_2024(unplayed_last: int = 0, post: list[tuple] = ()) -> pd.DataFrame:
    d = pd.read_csv(FIX / "nfl_reg_2022_2024.csv")
    d = d[(d.season == 2024) & (d.week <= 18)].copy()
    # 18:00 UTC = 1-2 pm ET: same day in either zone, as fetch_schedules stores a daytime kickoff.
    d["gameday"] = (pd.Timestamp("2024-09-05 18:00") + pd.to_timedelta((d.week - 1) * 7, unit="D")).dt.strftime("%Y-%m-%d %H:%M:%S")
    if unplayed_last:
        d.loc[d.index[-unplayed_last:], ["home_score", "away_score"]] = float("nan")
    rows = [{"season": 2024, "week": w, "home_team": h, "away_team": a, "home_score": hs, "away_score": as_,
             "gameday": day if " " in day else f"{day} 18:00:00"} for w, h, a, hs, as_, day in post]
    return pd.concat([d, pd.DataFrame(rows)], ignore_index=True)


@pytest.fixture
def live(monkeypatch):
    calls = []
    meta = pd.read_csv(FIX / "nfl_divisions.csv")
    monkeypatch.setattr(routes.teams_data, "fetch_team_conferences", lambda: meta)
    monkeypatch.setattr(routes, "_load_models_cached", lambda: {"model_version": "test"})
    monkeypatch.setattr(routes, "_load_game_history", lambda season: pd.DataFrame())

    def predict(models, home, away, history, **kw):
        calls.append((home, away, kw.get("gameday"), kw.get("rest_days")))
        return {"home_win_prob": 0.6}

    monkeypatch.setattr(routes, "_predict_game_from_models", predict)
    monkeypatch.setattr(routes.kalshi_lines, "championship_prices", lambda teams: {"KC": 0.2})
    monkeypatch.setattr(routes.kalshi_lines, "game_win_probability", lambda h, a, k: None)

    def run(schedule):
        monkeypatch.setattr(routes.schedules, "fetch_schedules", lambda seasons, force_refresh=False: schedule)
        return routes._get_playoffs_live(2024, n_sims=500)

    run.calls = calls
    return run


def test_payload_shape(live):
    out = live(schedule_2024(unplayed_last=16))
    assert out["sport"] == "nfl" and out["field_set"] is False and 0 < out["modal"]["freq"] < 1
    assert len(out["teams"]) == 32 and len(out["games"]) == 13
    assert {"conference", "seed_odds", "make_playoffs", "reach", "champion", "market_champion", "seed"} <= set(out["teams"][0])
    sb = [g for g in out["games"] if g["round"] == 4]
    assert len(sb) == 1 and sb[0]["site"] == "neutral" and sb[0]["half"] is None
    div = {g["id"]: g for g in out["games"] if g["round"] == 2}
    assert div["AFC-DIV-1"]["a"] == out["modal"]["AFC"][0] and div["AFC-DIV-1"]["b"] is None  # 1 seed hosts the lowest
    assert div["AFC-DIV-2"]["a"] is None and div["AFC-DIV-2"]["p_a"] is None
    wc = next(g for g in out["games"] if g["id"] == "AFC-WC-2v7")
    assert (wc["a"], wc["b"]) == (out["modal"]["AFC"][1], out["modal"]["AFC"][6]) and wc["p_a"] == 0.6
    kc = next(t for t in out["teams"] if t["team"] == "KC")
    assert kc["market_champion"] == 0.2 and next(t for t in out["teams"] if t["team"] == "BUF")["market_champion"] is None


def test_rest_runs_from_previous_game_and_bye(live):
    live(schedule_2024())
    by_game = {(h, a, day): rest for h, a, day, rest in live.calls}
    # No week-19+ rows, so the default dates apply: week 18 (synthetic) 2025-01-02, wild card 01-09, divisional 01-16.
    wc = [rest for (h, a, day), rest in by_game.items() if (h, a) == ("BUF", "DEN")]
    div_kc = [rest for (h, a, day), rest in by_game.items() if h == "KC" and a == "DEN"]
    assert wc and div_kc and div_kc[0][0] > wc[0][0]  # the 1 seed's bye: more rest than a wild-card team


def test_postseason_rows_are_not_regular_season(live):  # Review Focus 1
    post = [(19, "BUF", "DEN", 10.0, 31.0, "2025-01-12")]
    out = live(schedule_2024(post=post))
    assert out["field_set"] is True and out["modal"]["AFC"] == REAL[2024]["AFC"] and out["modal"]["freq"] == 1.0
    wc = next(g for g in out["games"] if g["id"] == "AFC-WC-2v7")
    assert wc["winner"] == "DEN"
    den = next(t for t in out["teams"] if t["team"] == "DEN")
    assert den["reach"]["2"] == 1.0


def test_default_dates_follow_week_18(live):  # final review: fixed Jan 9 fell before week 18
    out = live(schedule_2024())  # synthetic week 18 is 2025-01-02, no week-19+ rows
    dates = {g["round"]: g["date"] for g in out["games"]}
    assert dates == {1: "2025-01-08", 2: "2025-01-15", 3: "2025-01-23", 4: "2025-02-06"}
    wc = [rest for h, a, day, rest in live.calls if (h, a) == ("BUF", "DEN")]
    assert wc and wc[0] == (6, 6)


def test_listed_playoff_game_uses_its_own_date(live):  # final review: earliest day used for every game
    nan = float("nan")
    post = [(19, "BAL", "PIT", nan, nan, "2025-01-11"), (19, "BUF", "DEN", nan, nan, "2025-01-12")]
    out = live(schedule_2024(post=post))
    wc = {g["id"]: g["date"] for g in out["games"] if g["round"] == 1}
    assert wc["AFC-WC-2v7"] == "2025-01-12" and wc["AFC-WC-3v6"] == "2025-01-11"
    assert ("BUF", "DEN", "2025-01-12", (10, 10)) in live.calls


def test_night_game_keeps_its_eastern_date(live):  # CodeRabbit #119: gameday is a UTC kickoff
    # Sunday 2025-01-12 8:15 pm ET is stored as 2025-01-13 01:15 (UTC-naive).
    out = live(schedule_2024(post=[(19, "BUF", "DEN", float("nan"), float("nan"), "2025-01-13 01:15:00")]))
    assert next(g for g in out["games"] if g["id"] == "AFC-WC-2v7")["date"] == "2025-01-12"
    assert ("BUF", "DEN", "2025-01-12", (10, 10)) in live.calls


def test_et_day_of_a_real_midnight_utc_kickoff():  # CodeRabbit #119: 8 pm EDT is stored as 00:00 UTC
    assert routes._et_day("2025-09-06 00:00:00") == "2025-09-05"
    assert routes._et_day("2025-01-13 01:15:00") == "2025-01-12"
