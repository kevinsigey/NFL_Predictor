#!/usr/bin/env python3
"""margin_calibration_eval.py -- the preregistered #116 walk-forward eval (kevinsigey/NFL_Predictor#116).

Family of 3, Holm-adjusted:
  A          key-number margin PMF + game-specific sigma. Primary: per-game log loss of P(margin > L) at the
             closing spread_line L. Secondary: CRPS of the margin distribution, moneyline log loss (total log
             loss is untouched by A: it does not alter the totals path).
  B-beta     beta calibration of the moneyline.            Primary: per-game log loss. Secondary: Brier, AUC.
  B-venn     inductive Venn-Abers of the moneyline.        Same.

Baseline = the served model: ridge mu fitted on the fold's training seasons, Normal(mu, sigma) with the served
sigma (pooled out-of-fold ridge residuals, what `manifest.fit_sigmas` writes; not the per-fold `_honest_sigma`,
whose 2020 value of 57 is the pitfall in docs/moneyline_calibration_negative_result.md).

Every candidate for test window N is fitted on the out-of-fold predictions of windows < N only. The first
window (2020) has no earlier window, so it is the seed window: it is written out raw-only and is not scored.

Ship rule: the paired, game-clustered bootstrap 95% CI (2,000 resamples, seed SEED) of the mean per-game
primary diff (candidate - raw) lies entirely below 0, the Holm-adjusted p < 0.05, and no secondary metric's
CI lies entirely on the bad side.

    PYTHONPATH=src .venv/bin/python scripts/margin_calibration_eval.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from nfl_predictor.data import schedules
from nfl_predictor.evaluate import walk_forward
from nfl_predictor.models import game_outcome
from nfl_predictor.models import margin_calibration as mc

SEASONS = list(range(2018, 2027))
N_BOOT = 2000
SEED = 116
ALPHA = 0.05
OUT_DIR = Path(__file__).resolve().parents[1] / "output"


def _ll(p, y) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def build_frame(games: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """One row per game with raw and candidate outputs side by side."""
    folds = walk_forward.prepare_folds(games, min_train_seasons=2)
    sigma = game_outcome.sigma_from_residuals(walk_forward.oof_residuals(folds, "ridge", "margin"))
    cols = folds[0]["feature_cols"]

    oof = []
    for fold in folds:
        v = fold["val_df"]
        mu = walk_forward._fit_predict("ridge", fold["train_df"], v, cols)
        oof.append(pd.DataFrame({
            "season": v["season"].to_numpy(), "game_id": v["game_id"].to_numpy(), "week": v["week"].to_numpy(),
            "margin": v["margin"].to_numpy(float), "spread_line": v["spread_line"].to_numpy(float), "mu": mu,
        }).join(v[cols].reset_index(drop=True)))

    rows = []
    for j, test in enumerate(oof):
        t = test.copy()
        t["sigma_raw"] = sigma
        t["p_cover_raw"] = 1 - norm.cdf(t["spread_line"], t["mu"], sigma)
        t["p_win_raw"] = 1 - norm.cdf(0.0, t["mu"], sigma)
        t["crps_raw"] = mc.crps_normal(t["mu"], sigma, t["margin"])
        t["scored"] = j > 0
        if j > 0:
            tr = pd.concat(oof[:j], ignore_index=True)
            # A: |residual| model and key multipliers, earlier windows' OOF only.
            sm = mc.fit_sigma_model(tr[cols], tr["margin"] - tr["mu"])
            mult = mc.fit_key_multipliers(tr["mu"], mc.predict_sigma(sm, tr[cols]), tr["margin"])
            t["sigma_A"] = mc.predict_sigma(sm, t[cols])
            pmf = mc.margin_pmf(t["mu"], t["sigma_A"], mult)
            line = t["spread_line"].fillna(0.0)  # NaN lines are dropped from the primary below
            t["p_cover_A"] = np.where(t["spread_line"].notna(), mc.prob_above(pmf, line), np.nan)
            t["p_win_A"] = mc.prob_above(pmf, 0.0)
            t["crps_A"] = mc.crps_pmf(pmf, t["margin"])
            for k, v in mult.items():
                t[f"mult_{k}"] = v
            # B: calibrators on earlier windows' OOF raw moneyline.
            p_tr = 1 - norm.cdf(0.0, tr["mu"], sigma)
            y_tr = (tr["margin"] > 0).astype(int).to_numpy()
            params = mc.fit_beta(p_tr, y_tr)
            t["p_win_beta"] = mc.beta_transform(params, t["p_win_raw"])
            t["beta_a"], t["beta_b"], t["beta_c"] = params
            t["p_win_venn"] = mc.venn_abers(p_tr, y_tr, t["p_win_raw"])
        rows.append(t.drop(columns=cols))
    return pd.concat(rows, ignore_index=True), sigma


def _boot_idx(n: int) -> np.ndarray:
    return np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))


def _summ(stat_fn, n: int) -> dict:
    """Point estimate, percentile 95% CI and two-sided bootstrap p of a paired statistic over games."""
    est = float(stat_fn(np.arange(n)))
    boot = np.array([stat_fn(ix) for ix in _boot_idx(n)])
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return {"diff": est, "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "p": float(min(1.0, max(p, 1 / (N_BOOT + 1)))), "n": n}


def _mean_diff(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return lambda ix: d[ix].mean()


def evaluate(df: pd.DataFrame) -> dict:
    s = df[df["scored"]].reset_index(drop=True)
    assert s["game_id"].is_unique, "one row per game is what makes the bootstrap game-clustered"
    y_win = (s["margin"] > 0).astype(int).to_numpy()
    res = {}

    a = s[s["spread_line"].notna()].reset_index(drop=True)
    y_cov = (a["margin"] > a["spread_line"]).astype(int).to_numpy()
    res["A"] = {
        "primary": _summ(_mean_diff(_ll(a["p_cover_A"], y_cov), _ll(a["p_cover_raw"], y_cov)), len(a)),
        "secondary": {
            "crps": _summ(_mean_diff(s["crps_A"], s["crps_raw"]), len(s)),
            "moneyline_logloss": _summ(_mean_diff(_ll(s["p_win_A"], y_win), _ll(s["p_win_raw"], y_win)), len(s)),
            "total_logloss": {"diff": 0.0, "ci": [0.0, 0.0], "note": "A does not alter the totals path"},
        },
        "raw_primary_mean": float(_ll(a["p_cover_raw"], y_cov).mean()),
        "cand_primary_mean": float(_ll(a["p_cover_A"], y_cov).mean()),
    }
    nopush = a["margin"] != a["spread_line"]
    an, yn = a[nopush].reset_index(drop=True), y_cov[nopush.to_numpy()]
    res["A"]["sensitivity_excluding_pushes"] = _summ(
        _mean_diff(_ll(an["p_cover_A"], yn), _ll(an["p_cover_raw"], yn)), len(an))
    res["A"]["n_pushes"] = int((~nopush).sum())

    for name, col in (("B-beta", "p_win_beta"), ("B-venn", "p_win_venn")):
        p_c, p_r = s[col].to_numpy(), s["p_win_raw"].to_numpy()

        def auc_diff(ix, p_c=p_c, p_r=p_r):
            return roc_auc_score(y_win[ix], p_c[ix]) - roc_auc_score(y_win[ix], p_r[ix])

        res[name] = {
            "primary": _summ(_mean_diff(_ll(p_c, y_win), _ll(p_r, y_win)), len(s)),
            "secondary": {
                "brier": _summ(_mean_diff((p_c - y_win) ** 2, (p_r - y_win) ** 2), len(s)),
                "auc": _summ(auc_diff, len(s)),
            },
            "raw_primary_mean": float(_ll(p_r, y_win).mean()),
            "cand_primary_mean": float(_ll(p_c, y_win).mean()),
        }

    # Holm across the family of 3.
    names = list(res)
    order = sorted(names, key=lambda k: res[k]["primary"]["p"])
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * res[k]["primary"]["p"]))
        res[k]["primary"]["p_holm"] = running

    for k in names:
        prim = res[k]["primary"]
        reasons = []
        if not prim["ci"][1] < 0:
            reasons.append("primary CI does not lie entirely below 0")
        if not prim["p_holm"] < ALPHA:
            reasons.append("Holm-adjusted p >= 0.05")
        for m, v in res[k]["secondary"].items():
            worse = v["ci"][1] < 0 if m == "auc" else v["ci"][0] > 0
            if worse:
                reasons.append(f"secondary {m} worse (CI entirely on the bad side)")
        res[k]["verdict"] = "PASS" if not reasons else "FAIL"
        res[k]["reasons"] = reasons

    # Per-season point diffs (no CIs), for the doc.
    per_season = []
    for season, g in s.groupby("season"):
        gl = g[g["spread_line"].notna()]
        yc = (gl["margin"] > gl["spread_line"]).astype(int)
        yw = (g["margin"] > 0).astype(int)
        per_season.append({
            "season": int(season), "n": len(g),
            "A_cover_ll_diff": float((_ll(gl["p_cover_A"], yc) - _ll(gl["p_cover_raw"], yc)).mean()),
            "A_crps_diff": float((g["crps_A"] - g["crps_raw"]).mean()),
            "beta_ll_diff": float((_ll(g["p_win_beta"], yw) - _ll(g["p_win_raw"], yw)).mean()),
            "venn_ll_diff": float((_ll(g["p_win_venn"], yw) - _ll(g["p_win_raw"], yw)).mean()),
            "mean_sigma_A": float(g["sigma_A"].mean()),
        })
    res["per_season"] = per_season
    res["key_multipliers_by_window"] = (
        s.groupby("season")[[c for c in s.columns if c.startswith("mult_")]].first().round(4).reset_index()
        .to_dict(orient="records"))
    res["beta_params_by_window"] = (
        s.groupby("season")[["beta_a", "beta_b", "beta_c"]].first().round(4).reset_index().to_dict(orient="records"))
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    games = schedules.load_training_data(SEASONS)
    df, sigma = build_frame(games)
    res = evaluate(df)
    res["meta"] = {
        "seasons_loaded": SEASONS, "served_sigma": sigma, "n_boot": N_BOOT, "seed": SEED,
        "seed_window": int(df.loc[~df["scored"], "season"].iloc[0]),
        "scored_seasons": sorted(int(x) for x in df.loc[df["scored"], "season"].unique()),
        "n_games_total": len(df), "n_games_scored": int(df["scored"].sum()),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "margin_calibration_116_games.csv", index=False, float_format="%.6g")
    (args.out_dir / "margin_calibration_116_results.json").write_text(json.dumps(res, indent=2))

    for k in ("A", "B-beta", "B-venn"):
        p = res[k]["primary"]
        print(f"{k:7s} primary diff {p['diff']:+.5f} CI [{p['ci'][0]:+.5f}, {p['ci'][1]:+.5f}] "
              f"p={p['p']:.4f} p_holm={p['p_holm']:.4f} -> {res[k]['verdict']} {res[k]['reasons']}")
        for m, v in res[k]["secondary"].items():
            print(f"          {m:18s} {v['diff']:+.5f} CI [{v['ci'][0]:+.5f}, {v['ci'][1]:+.5f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
