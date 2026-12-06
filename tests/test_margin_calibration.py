"""#116 candidates: key-number margin PMF + sigma model, beta and Venn-Abers calibration. No network."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nfl_predictor import config
from nfl_predictor.api import routes
from nfl_predictor.features import build as feature_build
from nfl_predictor.models import game_outcome
from nfl_predictor.models import margin_calibration as mc

COLS = feature_build.FEATURE_COLUMNS


def _models(rng):
    X = pd.DataFrame(rng.normal(size=(60, len(COLS))), columns=COLS)
    y = X["rating_diff"] * 3 + rng.normal(size=60)
    ridge = game_outcome.fit_margin_regression(X, y)
    return {"chosen_candidate": "ridge", "game_outcome_model": ridge, "total_model": ridge,
            "feature_cols": COLS, "sigma": 13.1, "total_sigma": 12.3, "model_version": "v-test"}, X


@pytest.fixture
def served(monkeypatch):
    rng = np.random.default_rng(0)
    models, X = _models(rng)
    row = X.iloc[3]
    monkeypatch.setattr(feature_build, "build_features_for_game", lambda *a, **k: row)
    return models, row


def _serve(models):
    return routes._predict_game_from_models(models, "BAL", "KC", pd.DataFrame(), spread_line=-3.0, total_line=44.5)


def test_flags_default_off():
    assert config.NFL_MARGIN_PMF is False
    assert config.NFL_MONEYLINE_CALIBRATOR == "off"


def test_flags_off_served_output_is_byte_identical(served, monkeypatch):
    """With both flags off the hook is never entered and the payload is exactly the pre-#116 one."""
    models, row = served
    monkeypatch.setattr(config, "NFL_MARGIN_PMF", False)
    monkeypatch.setattr(config, "NFL_MONEYLINE_CALIBRATOR", "off")
    monkeypatch.setattr(mc, "apply_to_prediction", lambda *a, **k: pytest.fail("hook entered with flags off"))

    X = row.reindex(COLS).fillna(0).to_numpy().reshape(1, -1)
    margin = float(models["game_outcome_model"].predict(X)[0])
    total = float(models["total_model"].predict(X)[0])
    expected = game_outcome.margin_to_probabilities(margin, 13.1, spread_line=-3.0, total_line=44.5,
                                                     predicted_total=total, total_sigma=12.3)
    expected.update(predicted_margin=margin, predicted_total=total, sigma=13.1, total_sigma=12.3,
                    model_version="v-test")
    assert json.dumps(_serve(models)) == json.dumps(expected)


def test_flag_on_without_fitted_params_serves_raw(served, monkeypatch):
    models, _ = served
    monkeypatch.setattr(config, "NFL_MARGIN_PMF", False)
    monkeypatch.setattr(config, "NFL_MONEYLINE_CALIBRATOR", "off")
    raw = _serve(models)
    monkeypatch.setattr(config, "NFL_MARGIN_PMF", True)
    monkeypatch.setattr(config, "NFL_MONEYLINE_CALIBRATOR", "beta")
    on = _serve(models)
    assert {k: on[k] for k in raw} == raw
    assert on["home_win_prob_raw"] == raw["home_win_prob"]


def test_flag_on_with_params_corrects_and_keeps_raw(served, monkeypatch):
    models, _ = served
    rng = np.random.default_rng(1)
    Xf = pd.DataFrame(rng.normal(size=(200, len(COLS))), columns=COLS)
    models = dict(models, margin_pmf={"sigma_model": mc.fit_sigma_model(Xf, rng.normal(0, 13, 200)),
                                      "multipliers": {3: 1.9, 7: 1.3}},
                  moneyline_calibrator={"kind": "beta", "params": (1.2, 1.2, 0.0)})
    monkeypatch.setattr(config, "NFL_MARGIN_PMF", True)
    monkeypatch.setattr(config, "NFL_MONEYLINE_CALIBRATOR", "beta")
    out = _serve(models)
    assert out["home_cover_prob"] != out["home_cover_prob_raw"]
    assert out["home_win_prob"] == pytest.approx(float(mc.beta_transform((1.2, 1.2, 0.0), [out["home_win_prob_raw"]])[0]))
    assert out["home_win_prob"] + out["away_win_prob"] == pytest.approx(1.0)


def test_pmf_normalised_and_push_excluded():
    pmf = mc.margin_pmf([3.0, -7.0], [0.1, 13.0], {3: 1.9, 7: 1.3})
    assert pmf.sum(axis=1) == pytest.approx([1.0, 1.0])
    assert mc.prob_above(pmf[:1], 3.0)[0] == pytest.approx(0.0, abs=1e-6)   # margin == line is a push, not > line
    assert mc.prob_above(pmf[:1], 2.5)[0] == pytest.approx(1.0, abs=1e-6)


def test_key_multipliers_near_one_when_margins_follow_the_model():
    rng = np.random.default_rng(2)
    mu = rng.normal(0, 5, 20000)
    q = mc.discretised_normal(mu, 13.0)
    margins = np.array([rng.choice(mc.SUPPORT, p=row) for row in q])
    mult = mc.fit_key_multipliers(mu, 13.0, margins)
    assert set(mult) == set(mc.KEY_NUMBERS)
    assert all(abs(v - 1) < 0.08 for v in mult.values())


def test_key_multiplier_is_half_shrunk_ratio():
    # Every game on 3: empirical P(|m|=3) = 1, so the multiplier is 1 + 0.5 * (1/model - 1).
    model = mc.discretised_normal([0.0], 13.0)[0, np.abs(mc.SUPPORT) == 3].sum()
    assert mc.fit_key_multipliers([0.0] * 10, 13.0, [3] * 10)[3] == pytest.approx(1 + 0.5 * (1 / model - 1))


def test_crps_pmf_matches_normal_for_unweighted_wide_pmf():
    mu, y = np.array([2.0, -4.0]), np.array([7.0, -4.0])
    got = mc.crps_pmf(mc.margin_pmf(mu, 13.0, {}), y)
    assert got == pytest.approx(mc.crps_normal(mu, 13.0, y), abs=0.05)


def test_sigma_model_tracks_heteroscedastic_residuals():
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(3000, len(COLS))), columns=COLS)
    scale = np.where(X["div_game"] > 0, 20.0, 8.0)
    sm = mc.fit_sigma_model(X, rng.normal(0, scale))
    s = mc.predict_sigma(sm, X)
    assert s[X["div_game"] > 0].mean() > s[X["div_game"] <= 0].mean() + 5


def test_beta_is_monotone_and_near_identity_on_calibrated_data():
    rng = np.random.default_rng(4)
    p = rng.uniform(0.05, 0.95, 5000)
    a, b, c = mc.fit_beta(p, rng.uniform(size=5000) < p)
    assert (a, b, c) == pytest.approx((1, 1, 0), abs=0.15)
    grid = np.linspace(0.01, 0.99, 50)
    assert np.all(np.diff(mc.beta_transform((a, b, c), grid)) > 0)


def test_beta_negative_coefficient_is_refitted_at_zero():
    rng = np.random.default_rng(5)
    p = rng.uniform(0.05, 0.95, 3000)
    params = mc.fit_beta(p, rng.uniform(size=3000) < (1 - p))   # anti-calibrated scores
    assert params[0] >= 0 and params[1] >= 0
    assert np.all(np.diff(mc.beta_transform(params, np.linspace(0.01, 0.99, 50))) >= 0)


def test_venn_abers_in_unit_interval_and_close_to_calibrated():
    rng = np.random.default_rng(6)
    p = rng.uniform(0.05, 0.95, 2000)
    y = (rng.uniform(size=2000) < p).astype(int)
    out = mc.venn_abers(p, y, [0.2, 0.5, 0.8])
    assert np.all((out > 0) & (out < 1))
    assert out == pytest.approx([0.2, 0.5, 0.8], abs=0.08)


def _eval_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "margin_calibration_eval.py"
    spec = importlib.util.spec_from_file_location("margin_calibration_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_verdicts_and_holm_on_synthetic_frame():
    ev = _eval_module()
    rng = np.random.default_rng(7)
    n = 600
    margin = rng.normal(0, 13, n).round()
    df = pd.DataFrame({
        "season": 2021, "game_id": [f"g{i}" for i in range(n)], "margin": margin, "spread_line": 0.5,
        "scored": True, "crps_raw": 7.0, "crps_A": 7.0, "sigma_A": 13.0,
        "p_cover_raw": 0.5, "p_win_raw": 0.5,
        # A: perfect-ish foresight beats raw; B: identity, cannot pass.
        "p_cover_A": np.where(margin > 0.5, 0.7, 0.3), "p_win_A": 0.5,
        "p_win_beta": 0.5, "p_win_venn": 0.5, "beta_a": 1.0, "beta_b": 1.0, "beta_c": 0.0,
        **{f"mult_{k}": 1.0 for k in mc.KEY_NUMBERS},
    })
    res = ev.evaluate(df)
    assert res["A"]["verdict"] == "PASS"
    assert res["A"]["primary"]["ci"][1] < 0
    assert res["B-beta"]["verdict"] == "FAIL" and res["B-venn"]["verdict"] == "FAIL"
    holm = sorted(res[k]["primary"]["p_holm"] for k in ("A", "B-beta", "B-venn"))
    assert all(res[k]["primary"]["p_holm"] >= res[k]["primary"]["p"] for k in ("A", "B-beta", "B-venn"))
    assert holm == sorted(holm)
