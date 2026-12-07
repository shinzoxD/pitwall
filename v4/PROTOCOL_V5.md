# V5 protocol (written 2026-11-19 ~01:15, before any late-2026 race data exists)

## Development
* Walk-forward over 48 races: the last 29 original races (late 2024 – 2025) and the 19
  scoreable reserved-2026 races (whose one-shot V4 test is complete, `final/receipt.json`).
  33,240 clean-lap targets. Each race is predicted by a model trained on all earlier races.
* Selection metric: MAE over all 48 races; the 2026 subset is reported alongside.
* Ranges: historical binned split-conformal quantiles blended with the current race's own
  published residual quantiles (last 100 laps, weight 0.7 on the live part, only widening),
  chosen on the same development sequence (2026: 80% -> 80.4%, 90% -> 89.8% coverage).

## Untouched test
* The 2026 races that finish after the reserved corpus: Las Vegas (Nov 21/22), Qatar (Nov 29),
  Abu Dhabi (Dec 6). Downloaded with `acquire_late2026.py` (V3 parser, 48 h age gate).
* `score_late2026.py` scores BOTH `frozen_recipe.json` (V4) and `frozen_recipe_v5.json` on each
  race once, each race predicted from all earlier races. Results are written per race and
  never overwritten.
* Reported per race and pooled: V5, V4, last clean lap, median-of-3/5, mean-of-10, damped drift.
  Three races are a small sample; the pooled result is indicative, not conclusive.
