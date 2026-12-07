"""margin_calibration.py -- the #116 candidates (prereg: kevinsigey/NFL_Predictor#116).

A: a key-number margin PMF (the normal discretised to integers, reweighted at |m| in KEY_NUMBERS) plus a
   game-specific sigma from a second model of |residual|.
B: beta calibration (Kull et al. 2017) and inductive Venn-Abers, applied to the moneyline probability.

Everything here is fitted by the caller on earlier walk-forward windows only. The serving hook
`apply_to_prediction` is reached only when a flag in `config` is on (both default OFF), and it leaves the
prediction untouched when the fitted parameters are absent. Results: docs/margin_calibration_116.md.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from . import game_outcome

logger = logging.getLogger(__name__)

#: Prereg A, fixed before any run.
KEY_NUMBERS = (1, 3, 4, 6, 7, 10, 14)
SHRINK = 0.5
#: Integer margins the PMF covers. The largest NFL margin on record is 59; mass beyond +/-80 is nil.
SUPPORT = np.arange(-80, 81)
#: Floor on a predicted sigma, a sanity guard only (a ridge on |residual| can in principle go to zero).
MIN_SIGMA = 1.0

_EPS = 1e-6


# --- A: key-number PMF ---------------------------------------------------------------------------

def discretised_normal(mu, sigma) -> np.ndarray:
    """(n, len(SUPPORT)) integer PMF: P(m) = Phi(m + .5) - Phi(m - .5) under Normal(mu, sigma), renormalised."""
    mu = np.atleast_1d(np.asarray(mu, float))[:, None]
    sigma = np.broadcast_to(np.atleast_1d(np.asarray(sigma, float)), mu.shape[:1])[:, None]
    q = norm.cdf(SUPPORT + 0.5, mu, sigma) - norm.cdf(SUPPORT - 0.5, mu, sigma)
    return q / q.sum(axis=1, keepdims=True)


def fit_key_multipliers(mu, sigma, margins) -> dict[int, float]:
    """Per key number k: empirical P(|m| = k) / mean discretised-normal P(|m| = k), shrunk SHRINK toward 1."""
    q = discretised_normal(mu, sigma)
    absm = np.abs(np.rint(np.asarray(margins, float))).astype(int)
    out = {}
    for k in KEY_NUMBERS:
        model_freq = q[:, np.abs(SUPPORT) == k].sum(axis=1).mean()
        out[k] = float(1.0 + SHRINK * ((absm == k).mean() / model_freq - 1.0))
    return out


def margin_pmf(mu, sigma, multipliers: dict[int, float]) -> np.ndarray:
    w = np.ones(len(SUPPORT))
    for k, v in multipliers.items():
        w[np.abs(SUPPORT) == int(k)] = v
    p = discretised_normal(mu, sigma) * w
    return p / p.sum(axis=1, keepdims=True)


def prob_above(pmf: np.ndarray, line) -> np.ndarray:
    """P(margin > line) per row. An integer line excludes the push, as `margin > line` does."""
    line = np.broadcast_to(np.atleast_1d(np.asarray(line, float)), pmf.shape[:1])[:, None]
    return (pmf * (SUPPORT[None, :] > line)).sum(axis=1)


def crps_pmf(pmf: np.ndarray, y) -> np.ndarray:
    """Exact CRPS of an integer-supported distribution: sum over integers t of (F(t) - 1[y <= t])^2."""
    y = np.asarray(y, float)[:, None]
    return ((pmf.cumsum(axis=1) - (SUPPORT[None, :] >= y)) ** 2).sum(axis=1)


def crps_normal(mu, sigma, y) -> np.ndarray:
    mu, sigma, y = (np.asarray(a, float) for a in (mu, sigma, y))
    z = (y - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def fit_sigma_model(X: pd.DataFrame, residuals) -> dict:
    """Ridge (the served margin pipeline) on |residual|, scaled so the mean prediction equals the residual SD.

    The served sigma is the SD of out-of-fold residuals; the ratio SD/mean|r| maps the |r| model onto that same
    scale without assuming normal tails.
    """
    r = np.asarray(residuals, float)
    model = game_outcome.fit_margin_regression(X, pd.Series(np.abs(r), index=X.index))
    return {"model": model, "scale": float(np.std(r, ddof=1) / np.mean(np.abs(r)))}


def predict_sigma(sigma_model: dict, X: pd.DataFrame) -> np.ndarray:
    return np.maximum(sigma_model["model"].predict(X.fillna(0)) * sigma_model["scale"], MIN_SIGMA)


# --- B: moneyline calibrators --------------------------------------------------------------------

def fit_beta(p, y) -> tuple[float, float, float]:
    """Beta calibration: logit q = a ln p - b ln(1-p) + c, unpenalised. A negative a or b is refitted at 0
    (Kull et al.'s rule, which keeps the map monotone)."""
    p = np.clip(np.asarray(p, float), _EPS, 1 - _EPS)
    y = np.asarray(y, int)
    f = np.column_stack([np.log(p), -np.log(1 - p)])
    keep = [0, 1]
    while keep:
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(f[:, keep], y)
        coef = dict(zip(keep, lr.coef_[0]))
        neg = [j for j, v in coef.items() if v < 0]
        if not neg:
            return float(coef.get(0, 0.0)), float(coef.get(1, 0.0)), float(lr.intercept_[0])
        keep = [j for j in keep if j != neg[0]]
    rate = np.clip(y.mean(), _EPS, 1 - _EPS)  # both slopes clamped to 0: the base rate
    return 0.0, 0.0, float(np.log(rate / (1 - rate)))


def beta_transform(params, p) -> np.ndarray:
    a, b, c = params
    p = np.clip(np.asarray(p, float), _EPS, 1 - _EPS)
    return expit(a * np.log(p) - b * np.log(1 - p) + c)


def venn_abers(cal_p, cal_y, test_p) -> np.ndarray:
    """Inductive Venn-Abers: isotonic fits on the calibration set plus the test score labelled 0 and 1,
    merged as p1 / (1 - p0 + p1)."""
    cal_p = np.asarray(cal_p, float)
    cal_y = np.asarray(cal_y, float)
    out = np.empty(len(test_p))
    for i, s in enumerate(np.asarray(test_p, float)):
        x = np.append(cal_p, s)
        p0, p1 = (
            IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(x, np.append(cal_y, lab)).predict([s])[0]
            for lab in (0.0, 1.0)
        )
        out[i] = p1 / (1 - p0 + p1)
    return out


# --- serving hook (flag-gated) -------------------------------------------------------------------

def apply_to_prediction(result: dict, X: pd.Series, predicted_margin: float, spread_line, models: dict,
                        margin_pmf_on: bool, calibrator: str) -> dict:
    """Flag-gated corrections to one served prediction. Raw values are kept beside the corrected ones.

    Needs fitted parameters in the models dict (`margin_pmf`: {"sigma_model", "multipliers"};
    `moneyline_calibrator`: {"kind", "params"} for beta or {"kind", "cal_p", "cal_y"} for Venn-Abers).
    Without them it logs and returns the raw result: a flag can never turn on an unfitted correction.
    B is fitted on the raw normal probability, so it reads `home_win_prob_raw`, not A's output.
    """
    out = dict(result)
    out["home_win_prob_raw"] = result["home_win_prob"]
    out["home_cover_prob_raw"] = result.get("home_cover_prob")
    if margin_pmf_on:
        params = models.get("margin_pmf")
        if params is None:
            logger.warning("NFL_MARGIN_PMF is on but the models carry no fitted margin_pmf; serving raw")
        else:
            sigma = predict_sigma(params["sigma_model"], X.to_frame().T)
            pmf = margin_pmf([predicted_margin], sigma, params["multipliers"])
            out["home_win_prob"] = float(prob_above(pmf, 0.0)[0])
            out["away_win_prob"] = 1.0 - out["home_win_prob"]
            line = game_outcome._line_or_none(spread_line)
            if line is not None:
                out["home_cover_prob"] = float(prob_above(pmf, line)[0])
                out["away_cover_prob"] = 1.0 - out["home_cover_prob"]
            out["sigma_game"] = float(sigma[0])
    if calibrator != "off":
        cal = models.get("moneyline_calibrator")
        if cal is None or cal.get("kind") != calibrator:
            logger.warning("NFL_MONEYLINE_CALIBRATOR=%s but no matching fitted calibrator; serving raw", calibrator)
        else:
            raw = [out["home_win_prob_raw"]]
            p = beta_transform(cal["params"], raw) if calibrator == "beta" else venn_abers(cal["cal_p"], cal["cal_y"], raw)
            out["home_win_prob"] = float(p[0])
            out["away_win_prob"] = 1.0 - out["home_win_prob"]
    return out
