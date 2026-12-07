# V4 walk-forward pace study: protocol (written before any V4 model was fitted)

Date: 2026-11-18. Author: Claude (on the user's request to improve the local pace model).

## Question

Can the conditional clean-lap pace forecaster beat simple persistence references on the
reserved 2026 races when it (a) is retrained before every race using all earlier races, and
(b) receives new causal features describing what the rest of the field is doing right now?

## Data roles

* `artifacts/datasets/quality-v3/laps.parquet` (70 races, 2023-2025): development.
  Walk-forward predictions are made for the last 29 races (original validation +
  calibration + test partitions, 2024 Mexico City to 2025 Abu Dhabi). Every design
  choice (features, loss, iterations, recency weighting, driver identity, seeds) is selected
  only by MAE on these development predictions.
* `artifacts/datasets/season-2026-external-v3/laps.parquet` (20 races, 2026): final test.
  Scored once, after the recipe is frozen in `frozen_recipe.json`. Each 2026 race is
  predicted by a model fitted on all 70 original races plus only the 2026 races that
  finished before it.
* Disclosure: the frozen V3 native model was already scored on this 2026 cohort by the
  earlier Codex run (aggregate MAE 0.600921 vs last-clean 0.591936). Those aggregate
  numbers were read before this protocol; no per-race or per-lap 2026 errors were
  inspected and no 2026 data enters selection. A truly unseen check is possible on the
  remaining 2026 races (Las Vegas, Qatar, Abu Dhabi) once their archives are published.

## Targets and information contract

Unchanged from V3: eligible targets are `forecast.build_features(...).target_eligible`
rows (clean, dry, green, non-pit; at least three earlier completed clean laps). Every new
feature uses only laps whose `available_at` is at or before the target lap's `date_start`,
plus the current lap-start state (tyre, weather, gaps) that V3 already treats as known.
The final 2026 target set must equal the 9,605 row_ids of the V3 external evaluation.

## Comparators (all on identical targets)

last clean lap, median of last 3 / last 5 clean laps, mean of last 10, damped drift,
and the frozen V3 native CatBoost (saved predictions). Paired whole-race bootstrap
intervals (10,000 resamples of races) for each model-minus-reference MAE.

## Decision rule

The frozen V4 recipe is reported as an improvement only if its 2026 MAE is lower than
every persistence reference AND the paired whole-race 95% interval for the difference
against the strongest development reference (chosen on development MAE, recorded in
`frozen_recipe.json`) excludes zero. Otherwise the result is reported as no established gain.
Medians and p90 errors are reported alongside MAE.
