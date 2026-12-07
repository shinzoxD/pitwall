# Pitwall V4 pace model

V4 forecasts the duration of a driver's next clean racing lap from information available
when that lap starts. It replaces the frozen V3 CatBoost model (built by the earlier Codex
run) and keeps V3's data, target definition and information rules unchanged.

## What changed from V3

| Change | Why |
| --- | --- |
| **Retrained before every race** on all earlier races (walk-forward) | V3 was trained once on 2023–24 and never updated; the 2026 cars are a new regulation era |
| **Field features**: what other cars' most recently published clean laps did relative to their own recent pace (one-lap and three-lap windows, same-compound version, relative car pace) | Captures track evolution, wind and conditions shared by the whole field |
| **Car-ahead / car-behind features**: gap to the car that started this lap just before us, its pace vs ours, the car that followed us on the previous lap | Traffic is the main reason a lap differs from a driver's recent pace |
| **Stint and tyre history**: laps into the stint, tyre age when the stint began (used sets), change in interval since last lap, humidity, wind, track-temperature drift | Degradation and traffic dynamics |
| **Anchor = last clean lap** (trees learn the correction from it) instead of the median of five | Trees cannot extrapolate; on drying tracks the median anchor lagged by seconds |
| Driver identity removed | No measured benefit; 2026 has new drivers and teams |

All features use only laps whose publication time is at or before the target lap's start.
Checks: brute-force recomputation (800 rows, 0 mismatches), future-perturbation invariance,
live-truncation parity (193 forecasts from races cut mid-way, 0 mismatches), and
`tests/test_v4_features.py`.

## Development results (2023–2025 data only)

Walk-forward over the last 29 original races (late 2024 – end 2025), 23,635 clean-lap targets.
Every design choice was made on these numbers only.

| Model | MAE | Median error | RMSE |
| --- | ---: | ---: | ---: |
| **V4 (frozen recipe)** | **0.392 s** | 0.230 s | 0.943 |
| V4 with median-of-five anchor | 0.407 s | 0.228 s | 1.052 |
| V3 features, retrained each race | 0.461 s | 0.261 s | 1.116 |
| V3 frozen (Codex) | 0.462 s | 0.263 s | 1.119 |
| Last clean lap | 0.476 s | 0.250 s | 1.069 |
| Median of last 3 clean laps | 0.509 s | 0.271 s | 1.132 |

V4 beat the last-clean-lap reference in all 29 development races.

Tried and rejected on development data: recency weighting (half-life 180/365 days), depth 8,
RMSE and Huber losses, driver identity, in-race residual bias correction (+0.002 s), and
blending the two anchors.

## 2026 test result

One-shot run on 2026-11-19 (`v4/final/receipt.json`), recipe frozen beforehand
(`frozen_recipe.json`, three seeds averaged). 9,605 targets in 19 eligible races, the same
targets V3 was scored on. Each race was predicted by a model trained on all 70 original races
plus only the 2026 races before it.

| Model | MAE | Median error | p90 error | RMSE |
| --- | ---: | ---: | ---: | ---: |
| **V4 walk-forward** | **0.484 s** | **0.277 s** | **1.087 s** | **1.079** |
| V4 trained once on 2023–25 only | 0.486 s | 0.279 s | 1.091 s | 1.081 |
| V3 frozen (Codex) | 0.601 s | 0.331 s | 1.250 s | 1.448 |
| V3 tree/neural blend | 0.603 s | 0.342 s | 1.271 s | 1.392 |
| Last clean lap | 0.592 s | 0.311 s | 1.451 s | 1.217 |
| Median of last 3 | 0.635 s | 0.334 s | 1.490 s | 1.414 |

Paired whole-race bootstrap (10,000 resamples) of V4 minus reference MAE:

* vs last clean lap: **−0.108 s**, 95% interval [−0.132, −0.086]
* vs V3 frozen: **−0.117 s**, [−0.259, −0.042]
* vs V3 blend: −0.119 s, [−0.249, −0.049]

Pre-registered decision: **improvement established** (lower MAE than every persistence
reference, and the interval against the last-clean reference excludes zero). V4 beat the
last-clean reference in 18 of 19 races (Spa 2026: 0.432 vs 0.426 s). Retraining before each
race added only 0.002 s over a model fitted once on 2023–25; the gain comes from the features
and the last-lap anchor, which transferred to the new 2026 cars.

**Ranges under-covered in 2026:** the 80% range covered 75.7% of laps (worst race 64%), the 90%
range 87.0%. Calibration came mostly from 2024–25 errors, and 2026 laps are noisier. Fixing
this is the first V5 target.

Earlier aggregate V3-on-2026 numbers were known before this protocol; no per-race or per-lap
2026 errors were looked at before the run.

## V5 and V6 (developed after the 2026 test)

After the one-shot test, the 2026 races became development data. V5 and V6 were selected on a
48-race walk-forward (29 late-2024/2025 races + 19 2026 races, 33,240 targets), so their
numbers below are development numbers. Their untouched test is the late-2026 races.

| Model | All 48 races | 2024–25 (29) | 2026 (19) | Adds |
| --- | ---: | ---: | ---: | --- |
| **V9E3** | **0.4017 s** | **0.3780 s** | **0.4599 s** | V8E3 with race-control features for the two tree models (blue flags for the driver, blue flags on track, time since the last caution period, DRS state); MLP unchanged |
| V8E3 | 0.4053 s | 0.3811 s | 0.4649 s | V6E3 with fresh-tyre features (clean laps in current stint, last stint lap vs anchor, field gain after earlier stops) |
| V6E3 | 0.4074 s | 0.3834 s | 0.4665 s | 37.5% CatBoost + 37.5% sklearn HistGradientBoosting (64 leaves) + 25% small MLP, all on V6 features |
| V6E | 0.4099 s | 0.3848 s | 0.4718 s | 50/50 average of V6 CatBoost and an sklearn HistGradientBoosting model on the same features |
| V6 | 0.4124 s | 0.3870 s | 0.4749 s | previous laps' sector times and speed-trap speeds vs recent median; straight-line speed vs field |
| V5 | 0.4151 s | 0.3896 s | 0.4778 s | short-term trend (last two clean laps' change, 3-lap slope, last-vs-previous lap); l2 = 3 |
| V4 recipe (same seed) | 0.4188 s | 0.3922 s | 0.4844 s | — |

Paired whole-race bootstrap: V5 − V4 = [−0.0055, −0.0020] s (better in 37 of 48 races);
V6 − V5 = [−0.0041, −0.0009] s overall (40 of 48 races), [−0.0068, +0.0029] s on 2026 alone;
the CatBoost/sklearn blend (30% sklearn) − V6 = [−0.0037, −0.0011] s. The sklearn model alone
scored 0.4138 s, close to CatBoost, so the gain comes from their different errors. Adding a
small MLP (alone 0.4255 s, clearly weaker) at 25% weight improved the blend again: V6E3 − V6E =
[−0.0047, −0.0006] s. V6E3 ranges on 2026 development races: 80.8% / 90.4% coverage.
V8E3 − V6E3 = [−0.0046, +0.0001] s (likely but not established; lower on both eras and on
median error 0.234 vs 0.238 s). V8E3 ranges on 2026: 80.7% / 90.3%. The stint model shipped
with V8E3 (same settings, V8 features) was validated afterwards: ten-lap total error 4.15 s vs
4.23 s with V6 features (one-lap-ahead 0.428 s; 2026 0.492 s).
V9E3 − V8E3 = [−0.0059, −0.0013] s (better in 32 of 48 races; 2026 alone [−0.0108, +0.0007]).
It came from an error analysis of V8E3: laps where the driver had been shown a blue flag in the
previous 120 s (853 laps) had 1.02 s error and a +0.5 s optimistic bias; V9E3 cuts that to
0.85 s, other laps are unchanged. Components: CatBoost 0.4103 → 0.4059, sklearn 0.4122 → 0.4075;
the MLP got worse with the new inputs (0.4236 → 0.4259) so it keeps the V8 inputs (`mlp_drop`).
Blend weights were not re-tuned. Ranges on 2026: 80.8% / 90.3%. Rejected in the same round:
team-mate pace (no information beyond the whole field's pace).
Small but consistent gains; the late-2026 races will show whether they hold.

**V10 (car telemetry, 2026-11-26).** OpenF1 car_data (~4 Hz) summarised per earlier clean lap: top speed,
full-throttle share, lift-and-coast share, clipping share (speed falling at full throttle in top gear),
brake share, mean speed. CatBoost 0.4059 -> 0.4001, sklearn 0.4075 -> 0.4063, MLP worse (0.4236 -> 0.4245).
The pre-registered blend V10E3 0.4013 vs V9E3 0.4017: interval [-0.0015, +0.0007] -> not adopted.
CatBoost-with-telemetry alone vs V9E3: -0.0016 [-0.0027, -0.0006], 33/48 races; picked after seeing the
results, so frozen only as a candidate (V10C, `frozen_recipe_v10c.json`) to be judged on Qatar and
Abu Dhabi 2026 (Las Vegas excluded from its test). V9E3 stays the default.

**Noise floor (2026-11-23).** The same learner given information no forecast can have (the next lap,
the field on the same lap) reaches 0.325 s; V9E3 0.402 s; repeat-last-lap 0.510 s. V9E3 has closed
about 58% of that gap; the remaining achievable gain for any causal model is below 0.08 s.

Tried and rejected for V5/V6: longer CatBoost training (2,500 rounds at 0.015: +0.0006 s only),
straight-line speed relative to the cars ahead/behind (no gain), 2026 era marker, recency weighting (120/365-day half-life,
worse even on 2026), driver identity, stronger regularisation (l2 = 30), and a relative
(ratio) target. The ratio target first failed badly (0.711 s) because MAE leaf steps do not
scale with the target; a percent-scaled version worked (0.4198 s) but lost to seconds (0.4180 s).

Where error remains: 2026 laps are noisier in every race state (traffic, tyre age, stint
phase), consistent with lap-to-lap energy management in the new cars; early-stint laps and
Kuala Lumpur (consistently optimistic, +0.18 s) are the weakest spots.

## Multi-lap stint forecasts

A separate direct model forecasts 1–10 laps ahead on the current tyres (same stint, clean
target laps). Development results (27 races, last-lap anchor):

| Laps ahead | V4 multi-lap | Last clean lap |
| ---: | ---: | ---: |
| 1 | 0.409 s | 0.476 s |
| 5 | 0.545 s | 0.689 s |
| 10 | 0.646 s | 0.838 s |
| Sum over 10 laps (12,113 windows) | 4.01 s | 5.44 s |

Weather and traffic are held at their lap-start values; pit stops, incidents and rain are not
modelled. Windows require the future laps to be clean and in the same stint, so this is a
conditional degradation forecast, not a race simulation.

Over the 48-race development set, the stint model's ten-lap total error was 4.23 s with V6
features and 4.15 s with V8 features, vs 5.65 s for repeating the last clean lap (15,171 windows).

## Prediction ranges

V4 used sequential split-conformal ranges: residual quantiles from earlier races only, in four
bins of lap-start difficulty (recent lap-time spread, close traffic). They were well calibrated
on 2024–25 (81% / 90%) but too narrow on 2026 (75.7% / 87.0%).

V5/V6 blend those historical quantiles with the quantiles of the current race's own errors on
laps already published (last 100 laps, weight 0.7, only widening). On the 48-race development
sequence: 2026 coverage 80.4% (80% range, mean width 1.44 s) and 89.8% (90% range, 2.17 s);
2024–25 84% / 92% (slightly conservative). Worst 2026 race 74% / 83%.

## Limits

* Same archival information contract as V3: historical publication times are reconstructed,
  and retrospective flags decide which past laps count as clean.
* Forecast cutoff = lap start. Lap n-1's end and lap n's start differ by about 1 ms of archive rounding,
  so in 50% of rows the lap just completed counts as unpublished, and the forecast is in effect two laps
  ahead (V10C dev MAE 0.413 s on those rows vs 0.336 s on the others). This applies to every Task-A recipe and
  reference alike. Task B (`taskb.py`, forecast at lap start + 1 s) removes it: CatBoost + telemetry 0.367 s
  vs 0.400 s on the same 48 races and laps (48/48 races better). Frozen as V10C-B (2026-11-27) for Qatar and
  Abu Dhabi. The live runner and predictor use the lap-start cutoff by default (`--cutoff-tol 1` = Task B).
* 2026 VSC wording: the V3 parser does not recognise "VSC ENDING" (2026 race control), so after a 2026
  race's first VSC every lap was dropped as neutralised. The 2026 results in this card (including the V4
  one-shot test) therefore cover ~60% of the clean laps, mostly before the first VSC. No leak, no wrong
  clean labels. `parser_shim.py` fixes it (secondary scores and live tools); registered scores keep V3.
* Clean, dry, green, non-pit target laps only.
* 2026 regulation change: the model has had only earlier 2026 races to learn the new cars from.
