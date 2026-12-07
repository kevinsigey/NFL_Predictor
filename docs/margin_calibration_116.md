# #116: key-number margin PMF + sigma, beta and Venn-Abers moneyline calibration

**Date:** 2026-12-05. **Issue:** kevinsigey/NFL_Predictor#116. **Verdict: all three FAIL. All flags stay OFF.**

## The prereg (quoted from the issue, written before any run)

> **Prereg A: key-number margin distribution + game-specific sigma (rank 5)**
> - **Baseline:** the served normal(mu, sigma) for home margin.
> - **Candidate:** a discrete margin PMF: the normal discretised to integers, then reweighted by key-number
>   multipliers at |m| ∈ {1, 3, 4, 6, 7, 10, 14}, fitted on training folds only (empirical frequency ÷
>   discretised-normal frequency, shrunk 50% toward 1, renormalised); plus sigma from a second model of
>   |residual| on the existing features (training folds only).
> - **Primary metric:** paired per-game log loss of P(home margin > L) at that game's closing spread line L,
>   where available in the repo's data. If no closing lines exist, use L = round-to-half of the model's own
>   mu ± {3, 7}, and say so.
> - **Secondary:** CRPS of the margin distribution. Moneyline and total log loss must not get worse.
> - **Data:** every walk-forward season walk_forward.py supports.
> - **Family:** A, B-beta and B-Venn-Abers form a family of 3, Holm-adjusted.
>
> **Prereg B: post-hoc calibration of the moneyline (rank 6; Platt already FAILED)**
> - **Candidates:** beta calibration (Kull et al. 2017) and inductive Venn-Abers, each fitted per walk-forward
>   window on earlier windows' out-of-fold predictions only.
> - **Primary:** paired per-game log loss. **Secondary:** Brier, plus AUC must not decline (the NBA bar: CI
>   excludes a decline).
>
> **Ship rule (binding)**
> - Walk-forward only.
> - The paired game-clustered bootstrap 95% CI (fixed seed, 2,000 resamples) must exclude zero in the
>   candidate's favour on the primary metric.
> - No secondary metric may be worse (CI entirely on the bad side = worse).
> - Raw output is stored beside the corrected output.
> - Otherwise the change ships as docs plus code behind a flag that stays OFF.

## Results

Scored: 1,604 games, test windows 2021–2026 (2026 through the games completed on 2026-12-05). Diff =
candidate − raw, mean per game; negative is better for losses, positive is better for AUC. Bootstrap:
2,000 game resamples, seed 116, percentile 95% CI. Every game had a closing `spread_line`, so A's primary uses
the real closing line (the mu ± {3, 7} fallback was not needed).

| Candidate | Primary (log loss) raw → cand | Diff | 95% CI | p | Holm p | Verdict |
|---|---|---|---|---|---|---|
| A: key-number PMF + sigma model (cover at closing line) | 0.7118 → 0.7107 | −0.00111 | [−0.00361, +0.00136] | 0.399 | 1.000 | **FAIL** |
| B-beta (moneyline) | 0.6365 → 0.6374 | +0.00090 | [−0.00298, +0.00450] | 0.618 | 1.000 | **FAIL** |
| B-Venn-Abers (moneyline) | 0.6365 → 0.6378 | +0.00131 | [−0.00415, +0.00643] | 0.657 | 1.000 | **FAIL** |

Secondary metrics:

| Candidate | Metric | Diff | 95% CI | Worse? |
|---|---|---|---|---|
| A | CRPS of margin (points) | −0.00737 | [−0.02756, +0.01266] | no |
| A | Moneyline log loss | +0.00087 | [−0.00163, +0.00347] | no |
| A | Total log loss | 0 | n/a | no (A does not touch the totals path) |
| B-beta | Brier | +0.00043 | [−0.00099, +0.00180] | no |
| B-beta | AUC | −0.00337 | [−0.00583, −0.00098] | **yes** |
| B-Venn-Abers | Brier | +0.00064 | [−0.00166, +0.00288] | no |
| B-Venn-Abers | AUC | −0.00704 | [−0.01363, −0.00013] | **yes** |

Per-season point diffs (no CIs; for reading only):

| Season | n | A cover LL | A CRPS | beta LL | Venn-Abers LL | mean sigma_A |
|---|---|---|---|---|---|---|
| 2021 | 285 | +0.0037 | +0.0117 | +0.0075 | +0.0059 | 12.88 |
| 2022 | 284 | −0.0062 | −0.0620 | +0.0031 | +0.0022 | 13.45 |
| 2023 | 285 | −0.0017 | −0.0046 | −0.0019 | −0.0118 | 12.68 |
| 2024 | 285 | +0.0015 | +0.0239 | +0.0002 | −0.0066 | 13.16 |
| 2025 | 285 | −0.0009 | −0.0006 | −0.0026 | +0.0076 | 13.32 |
| 2026 | 180 | −0.0043 | −0.0161 | −0.0019 | +0.0159 | 13.07 |

Fitted key multipliers were stable across windows: 3 ≈ 1.9, 7 ≈ 1.27, 6 ≈ 1.18, 10 and 14 ≈ 1.1–1.3,
1 ≈ 0.9, 4 ≈ 0.96. The key-number effect is real; it just does not move log loss at the closing line enough
to clear the bar.

Non-binding sensitivity: A's primary with the 40 pushes (margin exactly on an integer line) removed is
+0.00024 [−0.00235, +0.00277]. Most of A's small point gain comes from pricing pushes, which the continuous
normal cannot do.

## Verdicts against the ship rule

- **A: FAIL.** The primary CI includes zero (Holm p = 1.0). No secondary is worse.
- **B-beta: FAIL.** The primary CI includes zero, the point estimate is worse than raw, and pooled AUC declines.
- **B-Venn-Abers: FAIL.** Same as beta, with a larger AUC decline.

This agrees with the Platt result in `docs/moneyline_calibration_negative_result.md`: the served moneyline
is already about as well calibrated as a walk-forward recalibration can make it.

## How it was run (choices made before running, stated here)

- **Baseline** = the served model: ridge mu fitted on each fold's training seasons, Normal(mu, σ) with the
  served σ = 13.103 (SD of pooled out-of-fold ridge residuals, what `manifest.fit_sigmas` writes). Not the
  per-fold `_honest_sigma`, whose 2020 value of 57 is the pitfall the Platt doc records. The pooled σ uses
  residuals from later windows, which can only help the baseline, so the comparison leans against the candidates.
- **Seed window.** Every candidate for window N is fitted on the out-of-fold predictions of windows < N only
  (B says so; A uses the same rule so its |residual| model sees honest residuals, not in-sample ones). The
  first window, 2020, has no earlier window, so it is written out raw-only and not scored.
- **A's sigma model:** the served ridge pipeline fitted on |residual| with the ten served features, scaled by
  SD(r)/mean|r| of the training residuals so its mean matches the served σ's definition; floored at 1 point.
- **A's multipliers:** for each key k, empirical P(|m| = k) ÷ mean discretised-normal P(|m| = k) over the
  training games (using the sigma model's σ), then 1 + 0.5 × (ratio − 1); each game's PMF is renormalised.
- **Outcome** for A's primary is `margin > L`, so a push counts as not covering. That is literal to the prereg.
- **Beta** follows Kull et al.: unpenalised logistic fit on [ln p, −ln(1−p)]; a negative slope is clamped to 0
  and refitted. **Venn-Abers** is the inductive form: isotonic fits with the test score labelled 0 and 1,
  merged as p1 / (1 − p0 + p1).
- **Ship test** per candidate: primary CI entirely below 0, Holm-adjusted p < 0.05 across the 3, and no
  secondary CI entirely on the bad side. p is the two-sided bootstrap p.

## Caveats

- **AUC decline for beta.** Beta is monotone within a window, so within-season AUC is unchanged. The pooled
  AUC falls because each window has its own map, which reorders games across seasons. The prereg's AUC is the
  pooled one, so the decline counts. It does not change the verdict: beta's primary fails either way.
- Effects are small. A's −0.0011 is about 0.15% of log loss; the CI is about ±0.0025 wide. A real effect of
  A's size would need several times more games to detect.
- 2026 is a partial season (180 games).
- The raw cover log loss at the closing line (0.712) is worse than a coin flip (0.693): the model loses to the
  closing line. Neither candidate changes that.

## Code and outputs

- `src/nfl_predictor/models/margin_calibration.py`: the candidates and a flag-gated serving hook.
- `src/nfl_predictor/config.py`: `NFL_MARGIN_PMF` (default false) and `NFL_MONEYLINE_CALIBRATOR` (default
  `off`). With both off the hook is never entered, and `tests/test_margin_calibration.py` checks the served
  payload is byte-identical. With a flag on but no fitted parameters in the models, raw is served. No fitting
  path writes those parameters: since nothing passed, that is left out.
- `scripts/margin_calibration_eval.py`: the eval. Writes `output/margin_calibration_116_games.csv` (raw and
  candidate outputs per game, side by side) and `output/margin_calibration_116_results.json`.

```bash
PYTHONPATH=src .venv/bin/python scripts/margin_calibration_eval.py
PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_margin_calibration.py
```
