from test_nfl_seeding import META, REAL, reg_games

from nfl_predictor.playoffs.simulate import simulate_nfl


def remaining_from(season: int, n: int, p: float) -> list[tuple[str, str, float]]:
    return [(h, a, p) for h, a, _ in reg_games(season)[-n:]]


def test_complete_season_has_one_seeding():  # Review Focus 2
    out = simulate_nfl(reg_games(2024), [], META, lambda a, b, s, r, rested: 0.6, {}, n_sims=2_000)
    assert out["modal"]["freq"] == 1.0 and out["modal"]["AFC"] == REAL[2024]["AFC"]
    assert all(set(t["seed_odds"].values()) <= {0.0, 1.0} for t in out["teams"].values())


def test_reseed_sends_one_seed_to_lowest_survivor():
    # Every road team wins the wild-card round (DEN, PIT, LAC survive in the AFC), then the higher seed always wins:
    # KC (1) meets DEN (7), the lowest survivor, and reaches the conference round every time.
    out = simulate_nfl(reg_games(2024), [], META, lambda a, b, s, r, rested: 0.0 if r == 1 else 1.0, {}, n_sims=500)
    assert out["teams"]["KC"]["reach"]["3"] == 1.0 and out["teams"]["LAC"]["reach"]["3"] == 1.0
    assert out["teams"]["BUF"]["reach"]["2"] == 0.0 and out["teams"]["DEN"]["reach"]["3"] == 0.0


def test_one_seed_skips_wild_card_round():
    out = simulate_nfl(reg_games(2024), [], META, lambda *_: 0.5, {}, n_sims=500)
    assert out["teams"]["KC"]["reach"]["1"] == 0.0 and out["teams"]["KC"]["reach"]["2"] == 1.0


def test_fixed_result_overrides_draw():  # Review Focus 1
    fixed = {frozenset({"BUF", "DEN"}): "DEN"}
    out = simulate_nfl(reg_games(2024), [], META, lambda a, b, s, r, rested: 0.9, fixed, n_sims=500)
    assert out["teams"]["BUF"]["reach"]["2"] == 0.0 and out["teams"]["DEN"]["reach"]["2"] == 1.0


def test_super_bowl_is_neutral_and_the_only_neutral_game():
    sites = set()

    def p(a, b, s, r, rested):
        sites.add((r, s, rested, a))
        return 0.5

    simulate_nfl(reg_games(2024), [], META, p, {}, n_sims=200)
    assert {(r, s) for r, s, _, _ in sites} == {(1, "a_home"), (2, "a_home"), (3, "a_home"), (4, "neutral")}
    # Only the 1 seeds, and only in the divisional round, come off the bye.
    assert {(r, a) for r, _, rested, a in sites if rested} == {(2, "KC"), (2, "DET")}


def test_probabilities_add_up():
    out = simulate_nfl(reg_games(2024)[:-16], remaining_from(2024, 16, p=0.5), META, lambda *_: 0.55, {}, n_sims=4_000)
    t = out["teams"]
    assert len(t) == 32
    assert abs(sum(v["champion"] for v in t.values()) - 1) < 1e-9
    assert abs(sum(v["make_playoffs"] for v in t.values()) - 14) < 1e-9
    for k in "1234567":
        assert abs(sum(v["seed_odds"][k] for v in t.values()) - 2) < 1e-9
    assert 0 < out["modal"]["freq"] < 1


def test_same_seed_reproduces():
    args = (reg_games(2024)[:-16], remaining_from(2024, 16, p=0.5), META, lambda *_: 0.55, {})
    assert simulate_nfl(*args, n_sims=1_000) == simulate_nfl(*args, n_sims=1_000)
