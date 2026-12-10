from pathlib import Path

import pandas as pd
import pytest

from nfl_predictor.playoffs.seeding import seed_conferences

FIX = Path(__file__).parent / "fixtures"
META = {r.team: (r.conference, r.division) for r in pd.read_csv(FIX / "nfl_divisions.csv").itertuples()}

REAL = {  # cross-checked 2026-12-10 against each season's wild-card pairings (2v7, 3v6, 4v5 hosts) in the cache
    2022: {"AFC": ["KC", "BUF", "CIN", "JAX", "LAC", "BAL", "MIA"], "NFC": ["PHI", "SF", "MIN", "TB", "DAL", "NYG", "SEA"]},
    2023: {"AFC": ["BAL", "BUF", "KC", "HOU", "CLE", "MIA", "PIT"], "NFC": ["SF", "DAL", "DET", "TB", "PHI", "LA", "GB"]},
    2024: {"AFC": ["KC", "BUF", "BAL", "HOU", "LAC", "PIT", "DEN"], "NFC": ["DET", "PHI", "TB", "LA", "MIN", "WAS", "GB"]},
}


def reg_games(season: int) -> list[tuple[str, str, int]]:
    d = pd.read_csv(FIX / "nfl_reg_2022_2024.csv")
    d = d[(d.season == season) & (d.week <= 18)]
    return [(g.home_team, g.away_team, 2 if g.home_score == g.away_score else int(g.home_score > g.away_score)) for g in d.itertuples()]


@pytest.mark.parametrize("season", [2022, 2023, 2024])
def test_real_seeds_reproduce(season):
    assert seed_conferences(reg_games(season), META) == REAL[season]


# Synthetic leagues: conference "C" with divisions D1..D4, plus a non-conference filler team N.
def W(a, b):  # a beats b (a at home)
    return (a, b, 1)


def league(divs: dict[str, list[str]]) -> dict[str, tuple[str, str]]:
    meta = {t: ("C", d) for d, teams in divs.items() for t in teams}
    meta["N"] = ("O", "O1")
    return meta


def test_pct_not_wins_decides_and_tie_counts_half():
    meta = league({"D1": ["A", "B"]})
    games = [W("A", "N"), W("A", "N"), W("N", "A"), ("A", "N", 2),  # A 2-1-1 = .625
             W("B", "N"), W("B", "N"), W("B", "N"), W("N", "B"), W("N", "B")]  # B 3-2 = .600
    assert seed_conferences(games, meta)["C"] == ["A", "B"]


def test_two_team_division_tie_goes_to_head_to_head():
    meta = league({"D1": ["A", "B"]})
    games = [W("B", "A"), W("A", "N"), W("A", "N"), W("N", "B"), W("N", "B"), W("N", "A"), W("B", "N")]  # both 2-2
    assert seed_conferences(games, meta)["C"][0] == "B"


def _winners():
    # Division winners well clear of the wild-card race: W1 4-0, W2 4-1, W3 4-2 (all vs N).
    return [W("W1", "N")] * 4 + [W("W2", "N")] * 4 + [W("N", "W2")] + [W("W3", "N")] * 4 + [W("N", "W3")] * 2


def test_three_team_wildcard_sweep_picks_the_sweeper():
    meta = league({"D1": ["W1", "X1"], "D2": ["W2", "X2"], "D3": ["W3", "X3"], "D4": ["F1"]})
    games = _winners() + [
        # All 2-2. X1 swept X2 and X3 but has the WORST conference pct (2-2), so only the sweep rule seeds it first.
        W("X1", "X2"), W("X1", "X3"), W("F1", "X1"), W("F1", "X1"),
        W("X2", "X3"), W("X2", "F1"), W("N", "X2"),  # conference 2-1
        W("X3", "F1"), W("X3", "F1"),  # conference 2-2
    ]
    assert seed_conferences(games, meta)["C"][4:] == ["X1", "X2", "X3"]


def test_three_team_wildcard_without_sweep_falls_to_conference_pct():
    meta = league({"D1": ["W1", "X1"], "D2": ["W2", "X2"], "D3": ["W3", "X3"], "D4": ["F1"]})
    games = _winners() + [
        W("X1", "F1"), W("X1", "F1"), W("N", "X1"), W("N", "X1"),  # conference 2-0
        W("X2", "F1"), W("F1", "X2"), W("X2", "N"), W("N", "X2"),  # conference 1-1
        W("F1", "X3"), W("F1", "X3"), W("X3", "N"), W("X3", "N"),  # conference 0-2
    ]
    assert seed_conferences(games, meta)["C"] == ["W1", "W2", "W3", "F1", "X1", "X2", "X3"]


def test_same_division_filter_before_wildcard_compare():
    # X1 and Y1 share D1; X1 beat Y1. Y1 has the best conference pct of the three, so a naive three-team compare
    # would seed Y1 first. The NFL rule first keeps only X1 from D1, then X1 beats Z2 on conference pct.
    meta = league({"D1": ["W1", "X1", "Y1"], "D2": ["W2", "Z2"], "D3": ["W3"], "D4": ["F1"]})
    games = _winners() + [
        W("X1", "Y1"), W("F1", "X1"), W("N", "X1"), W("X1", "N"),  # X1 2-2, conference 1-1
        W("Y1", "F1"), W("Y1", "F1"), W("N", "Y1"),  # Y1 2-2, conference 2-1
        W("Z2", "F1"), W("F1", "Z2"), W("F1", "Z2"), W("Z2", "N"),  # Z2 2-2, conference 1-2
    ]
    assert seed_conferences(games, meta)["C"][4:] == ["X1", "Y1", "Z2"]


def test_coin_flip_is_alphabetical_without_rng():
    meta = league({"D1": ["B", "A"]})
    games = [W("A", "N"), W("B", "N")]
    assert seed_conferences(games, meta)["C"] == ["A", "B"]
