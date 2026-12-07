# Pitwall V4 / V5 pace models

This folder contains the work done after the original Codex run: a new pace model (V4) that
passed a pre-registered one-shot test on the 2026 races, and its successor (V5), which waits
for an untouched test on the remaining 2026 races.

## Results in one table

Next clean lap, mean absolute error (lower is better). All numbers are walk-forward: every
race is predicted by a model trained only on races before it.

| Model | 2024–25 development (29 races) | 2026 (19 races, 9,605 laps) |
| --- | ---: | ---: |
| V10C (frozen 2026-11-26 22:15, candidate: CatBoost alone + car telemetry; test = Qatar, Abu Dhabi) | 0.377 s | 0.457 s* |
| **V9E3** (frozen 2026-11-19 12:28, production default: V8E3 + race-control features) | 0.378 s | 0.460 s* |
| V8E3 (V6E3 + fresh-tyre features) | 0.381 s | 0.465 s* |
| V6E3 (CatBoost + sklearn boosting + small neural net) | 0.383 s | 0.466 s* |
| V6E (CatBoost + sklearn boosting, 50/50) | 0.385 s | 0.472 s* |
| V6 (frozen 2026-11-19) | 0.387 s | 0.475 s* |
| V5 (frozen 2026-11-19) | 0.390 s | 0.478 s* |
| **V4** (frozen 2026-11-19) | 0.392 s | **0.484 s (one-shot test)** |
| V3 frozen (Codex) | 0.462 s | 0.601 s |
| Repeat last clean lap | 0.476 s | 0.592 s |

\* V5–V9E3 were developed with the 2026 races (single seed), so their 2026 numbers are
development numbers. V9E3 vs V8E3 on the same 48 races: −0.0036 s, whole-race 95% interval
−0.0059 to −0.0013 s, better in 32 of 48 races; the gain is on laps where the driver had just
been shown a blue flag (being lapped: 1.02 → 0.85 s), other laps are unchanged. V4's 2026 number is a true held-out result: V4 beat the last-clean-lap
reference by 0.108 s (whole-race 95% interval −0.132 to −0.086 s) and V3 by 0.117 s
(−0.259 to −0.042 s), winning 18 of 19 races. All three recipes face the untouched late-2026 races.

Stint forecasts (1–10 laps ahead on current tyres), development, 48 races: total error over ten
laps 4.15 s vs 5.65 s for repeating the last clean lap (V8 features).

## Files

| File | Purpose |
| --- | --- |
| `V4_MODEL_CARD.md` | What changed, all results, limits |
| `PROTOCOL.md`, `PROTOCOL_V5.md` | Pre-registered rules for each test |
| `frozen_recipe.json`, `frozen_recipe_v5.json` | Exact frozen model recipes |
| `final/receipt.json` | One-shot V4 2026 test result (predictions, per-race table, intervals) |
| `RUN_LOG.md` | Chronological log of every experiment, including failures |
| `v4lib.py`, `v4b.py`, `v5.py` | Feature code (field, car-ahead, stint, trend features) and walk-forward training |
| `predictor.py` | Usable API: train, load, next-lap forecast with 80/90% ranges, stint forecast |
| `horizon.py` | Direct 1–10 lap stint model |
| `intervals.py`, `inrace.py` | Prediction-range calibration |
| `acquire_late2026.py`, `score_late2026.py` | Download and score Las Vegas / Qatar / Abu Dhabi 2026 when published |
| `example_replay.py` | Freeze a real race at a moment and print the forecasts |
| `v6.py` | Earlier-lap sector-time and speed-trap features |
| `v9.py` | Race-control features (blue flags, time since caution, DRS state) |
| `models/v9e3/` | Production V9E3 next-lap + stint models trained on all 90 races (default) |
| `scheduled_score.ps1`, `late2026_runs.log` | Run daily by the Windows task "Pitwall late-2026 scoring" (2026-11-24 to 12-12, 18:00) |
| `models/v8e3/` | Production V8E3 next-lap + stint models |
| `models/v6e3/` | Production V6E3 models |
| `v8.py` | Fresh-tyre features (clean laps in current stint, field gain after earlier stops) |
| `models/v6e/` | Production V6E models trained on all 90 races |
| `models/v6/` | Production V6 models trained on all 90 races |
| `pit_loss_by_circuit.csv`, `pitloss.py` | Green-flag pit-stop time loss per circuit |
| `OVERNIGHT_SUMMARY.md` | Plain-language summary of the overnight work |
| `models/v5/` | Production V5 models trained on all 90 races |

## Use it

```powershell
$py = "..\..\work\pitwall-venv\Scripts\python.exe"   # from outputs\pitwall-bench
& $py v4\example_replay.py 11412 0.45                # 2026 Interlagos, 45% through the race
```

```python
import sys; sys.path.insert(0, "v4")
import predictor as P
model = P.V4Predictor.load("v4/models/v9e3/next_lap")
forecasts = model.predict(race_laps, race_control={session_key: messages_so_far})
stint = model.predict_stint(race_laps, "v4/models/v9e3/stint", laps_ahead=10)
```

`race_control` is the list of OpenF1 `race_control` messages received so far; only messages timed
before each car's lap start are used. If it is omitted, the archived raw files are used (replays);
for a live race without messages, blue-flag counts read as zero and V9E3 behaves close to V8E3.

`race_laps` uses the normalized archive schema (`artifacts/datasets/*/laps.parquet`): the race's
completed laps plus one row per car for the lap now starting, with `lap_duration` missing.
V6 also uses earlier laps' `duration_sector_1..3`, `i1_speed`, `i2_speed`, `st_speed` (OpenF1
`laps` endpoint); if those columns are absent they are looked up in the local raw archive cache.

## Production default (since 2026-12-05): `models/v11_live`

Task B timing (forecast 1 s into the lap) + 2018-2022 history + the 2026 VSC fix, CatBoost x3, no car
telemetry (the live feed has none; with the history in, telemetry added ~nothing: dev 0.3625 vs 0.3625 on the
same rows). Trained on 180 races. `live_runner.py` uses it by default, and `predictor.predict` applies the
timing stored in the model (1 s here, 0 for the V4-V9E3 models). Strategy tools keep `models/v9e3` (stint
model). Retrain: `python v4/train_live_v11.py v4/models/v11_live_new`, then swap the folder.

## Task B: forecast issued 1 s into the lap (added 2026-11-27)

Every number above uses the inherited "lap start" cutoff. In the archive, the end of lap n-1 and the start of
lap n (the same crossing of the line) differ by about a millisecond of rounding, so in half of all forecasts
the lap that had just finished counted as "not yet published" and the model was really forecasting two laps
ahead. Task B (`taskb.py`) issues the forecast 1 s after the lap starts, so the lap just completed is always
known. Nothing from inside the lap being forecast is used.

Same 48 development races, same 33,240 laps:

| | Old timing (Task A) | Task B |
| --- | ---: | ---: |
| Repeat last clean lap | 0.510 s | 0.452 s |
| V9E3 | 0.402 s | – |
| CatBoost + telemetry (V10C shape) | 0.400 s | **0.367 s** |

Task B beats the same model on old timing by 0.033 s per lap in all 48 races, and beats Task B's own
"repeat last clean lap" by 0.085 s (19%). On laps where the timing makes no difference, the two are equal
(0.389 vs 0.388 s), so the gain comes only from the fixed timing. The recipe is frozen as
`frozen_recipe_v10c_b.json` and is scored separately on Qatar and Abu Dhabi (`score_late2026_taskb.py`,
`late2026_taskb/`). The older recipes keep the old timing, so their test stays as registered.

## 2026 parser bug: "VSC ENDING" (found 2026-11-30)

From 2026, race control writes `VSC ENDING` instead of `VIRTUAL SAFETY CAR ENDING`. The inherited V3 parser
only knows the long form, so in a 2026 race with a VSC every lap after the first VSC was labelled
neutralised and dropped (as a target and as history). Nothing leaked and no lap was wrongly labelled clean,
but **all 2026 numbers above cover only ~60% of the clean laps** (11,138 of 19,270), mostly before the
first VSC, and the models learned 2026 from that part only. 2018-2025 data are unaffected.

`parser_shim.py` rewrites the short form before the unchanged parser (`build_vscfix.py` checks that without
the shim the released file is reproduced exactly). Official late-2026 scores keep the registered V3 parser;
secondary scores with the shim go to `vscfix_scores/`. Live tools use the shim.

## More history: 2018-2022 via FastF1 (added 2026-11-30)

With an F1 TV account FastF1 reads F1's own timing archive. `fastf1_adapter.py` converts a race to the
OpenF1 shape for the same parser (2023 Bahrain vs OpenF1: all 1,056 laps matched, clean labels 99.8% equal).
`v11_dataset.py`: 100 races 2018-2022, 72,421 clean laps (training history only). Dev, same 48 races,
Task B timing, same 33,614 laps:

| | MAE | vs Task B CatBoost |
| --- | ---: | ---: |
| Task B CatBoost + telemetry (frozen V10C-B shape) | 0.3682 s | |
| + 2018-2022 history | 0.3629 s | -0.0052 [-0.0075, -0.0028], 39/48 races |
| + 2018-2022 history + VSC fix | 0.3625 s | -0.0056 [-0.0079, -0.0032]; 2026 -0.0067 |
| **V11B** = the above with 2800 iterations (pre-registered check) | **0.3618 s** | -0.0064 [-0.0086, -0.0040]; 2026 -0.0077, 15/19 races |

V11B is frozen (`frozen_recipe_v11b.json`, 2026-11-30 03:40, sha256 8cde1ff0...) for one untouched race,
Abu Dhabi 2026 (`score_late2026_v11.py` -> `late2026_v11/`, run by `score_new_races.ps1`). It pins the exact
data files. It needs car telemetry, so it is not a live model; `train_live_v11.py` makes a live-capable
variant without telemetry (`models/v11_live`, opt-in, use with `--cutoff-tol 1`).

## Las Vegas 2026: first untouched race (official, scored 2026-11-25)

V9E3 0.473 s · V8E3 0.476 · V6E3 0.481 · V4 0.484 · V6E 0.484 · V5 0.488 · V6 0.491 · repeat last clean
lap 0.596 · best simple baseline (damped drift) 0.551. Every recipe beat every baseline; the default was
best. One race, so differences under ~0.02 s between recipes are noise. Production `models/v9e3` is now
retrained on 91 races (incl. Las Vegas). Telemetry (V10): the pre-registered three-model blend did not
pass (interval includes zero); the CatBoost part alone did better and is frozen as candidate V10C.

## Race tools (added 2026-11-23)

| Tool | What it does | How well it is tested |
| --- | --- | --- |
| `strategy_tool.py <session> <fraction> <driver>` | Pit now vs 1–5 laps later (12-lap time), rejoin position, undercut on the car ahead; safety-car aware | Undercut call right in 72% of 270 real cases (naive calculator 67%); 2026: 74% |
| `racesim.py <session> <fraction> [runs]` | Monte Carlo to the flag: expected finish, win / podium / points odds | 175 frozen race moments: win odds beat the historical win rate by position from half distance (not at a quarter); expected finishing order is no better than "current order + stops still owed" from half distance |
| `live_runner.py --replay <session>` / `--openf1 <session>` [`--cutoff-tol 1`] | Forecasts every car's next lap as data arrives; writes `live_snapshot.json`. `--cutoff-tol 1` = Task B timing (always uses the lap just finished; opt-in) | Las Vegas replay: 0.437 s, 80% range 84.8%. Same 708 laps, 90-race model: 0.474 s → 0.467 s with `--cutoff-tol 1`. Live OpenF1 needs a paid account (`OPENF1_TOKEN`) |
| `live_runner.py --fastf1 <recording> --year Y --event E` [`--cutoff-tol 1`] | Same forecasts from F1's own live-timing feed (needs an F1 TV account; recorder: `fastf1-venv python -m fastf1.livetiming save <recording>` started before lights out). `--fastf1-replay` steps through a finished recording | Las Vegas rebuilt as a live recording (`make_pseudo_recording.py`): 0.469 s vs 0.467 s through OpenF1 on the same 716 laps; forecasts differ by 0.008 s (median). ~35 s per update |
| `replay_page/` | Builds the interactive race replay page (`export_replay_data.py`, `build.py`) | Las Vegas 2026 page published privately |

Strategy inputs: fresh-tyre gain per new-stint lap (`strategy.py`; a fitted model did not beat the per-lap
median), circuit pit loss (`pit_loss_by_circuit.csv`), safety-car pit loss (`sc_pitloss.py`).

## After the next races

One command (about 48 h after each race) downloads what is published, scores every frozen
recipe once, and prints the head-to-head table:

```powershell
powershell -ExecutionPolicy Bypass -File v4\score_new_races.ps1
```

Or step by step:

```powershell
& $py v4\acquire_late2026.py                         # ~48 h after each race
& $py v4\score_late2026.py v4\frozen_recipe_v9e3.json # V9E3 (primary)
& $py v4\score_late2026.py v4\frozen_recipe_v8e3.json # V8E3, same races
& $py v4\score_late2026.py v4\frozen_recipe_v6e3.json # V6E3, same races
& $py v4\score_late2026.py v4\frozen_recipe_v6e.json  # V6E, same races
& $py v4\score_late2026.py v4\frozen_recipe_v6.json   # V6, same races
& $py v4\score_late2026.py v4\frozen_recipe_v5.json   # V5, same races
& $py v4\score_late2026.py v4\frozen_recipe.json      # V4, same races
```

Each race is scored once and never overwritten (`v4/late2026/<recipe>/<session>.json`).
This now runs automatically: the Windows scheduled task "Pitwall late-2026 scoring" runs
`scheduled_score.ps1` every day at 18:00 from 2026-11-24 to 2026-12-12 (log: `late2026_runs.log`).
After scoring, the same task retrains the production V9E3 model with the newly scored race(s)
(`retrain_after_race.ps1`: trains `models/v9e3_new`, swaps it in only on success, keeps the old one
as `models/v9e3_prev_<stamp>`; `models/v9e3/SOURCE.json` lists the late races included).
Remove it with `Unregister-ScheduledTask -TaskName "Pitwall late-2026 scoring"`.

Early look before the 48 h rule allows an official score (kept separate, never counted):
`python v4/preview_late2026.py <session_key> v4/frozen_recipe_v9e3.json ...` → `late2026_preview/`.
Las Vegas 2026 preview (710 laps): V9E3 0.473 s, V8E3 0.476 s, V4 0.484 s, last clean lap 0.596 s.

## Checks

* Causality: brute-force recomputation (0/800 mismatches), future-perturbation invariance,
  live-truncation parity (193 forecasts from races cut mid-way, 0 mismatches incl. V5 features),
  `tests/test_v4_features.py` (4 tests incl. V9 race-control), `tests/test_v4_predictor.py`
  (2 round trips incl. V9). V9 race-control features: 2,400 values recomputed from messages cut
  at lap start, 0 mismatches.
* One-shot discipline: `final_2026.py` refuses to run twice; it was dry-run on stand-in races first.
