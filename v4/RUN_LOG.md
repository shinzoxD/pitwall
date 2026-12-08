# V4/V5 run log (Claude, started 2026-11-18)

User instruction (2026-11-18): keep working until usage limits are hit, across at least two
5-hour windows. Only do work that improves the model or its evidence; no audit padding.
If a session is cut off, resume from the "Next" section below.
Update 2026-11-18 ~23:00 local: user wants work to continue at least until 07:00 on 2026-11-19.

## Rules
* Dev selection only on original 70 races (2023-2025) walk-forward over last 29 races.
* 2026 (20 races, 9,605 targets) is scored ONCE by `final_2026.py` after `frozen_recipe.json`.
* After that, 2026 becomes development data for V5; the next untouched test is the remaining
  2026 races (Las Vegas 2026-11-21/22, Qatar 2026-11-29, Abu Dhabi 2026-12-06) once the
  OpenF1 archive publishes them (V3 used a 48 h age gate).
* Long jobs: launch detached (`Start-Process powershell -File ...`) because T3 restarts kill
  harness background jobs; poll logs.

## Status
* Bug fixed: datetime unit mismatch (us vs ns) made all field features NaN in the first V4
  run; fixed with `_secs`; causality check: 0/800 mismatches, future-perturbation invariant.
* Dev results (MAE / median AE, 23,635 targets):
  last_clean 0.4762/0.2500; V3 frozen 0.4621/0.2629; v3feat walk-forward 0.4613/0.2606;
  v4_nofield 0.4220/0.2321; v4 0.4124/0.2279; v4_drv 0.4129; v4_hl365 0.4149; v4_hl180 0.4157;
  v4_it900 0.4114/0.2298; v4_it250 0.4179.
* StratLab lap model not benchmarked: needs unpublished N05 feature pipeline (FastF1 speed
  traps, team/cluster encodings, fuel), some same-lap inputs; their own 2024 val MAE 0.61-0.65 s.

## Roadmap
1. Finish grid (d8, rmse, huber, it900 x3 seeds) -> freeze recipe -> final_2026.py once.
2. Package V4: predictor API for a live race, tests, model card, docs/RESULTS update.
3. V5 (dev = everything through Brazil 2026): quantile intervals (P10/P50/P90, conformal),
   multi-lap stint forecasts for the simulator.
4. Plug pace model into the strategy simulator; re-test the planner.
5. Acquisition + one-shot scoring script for Las Vegas / Qatar / Abu Dhabi 2026.

## Next
(see bottom-most entries)

### 2026-11-18 23:30
* More dev: v4_d8 0.4137; v4_rmse 0.4299; v4_huber 0.4142; v4_it900 x3 seeds 0.4110/0.2291.
* Per-race dev: v4 beats last_clean in 27/29 races; losses = Spa 2025 and Silverstone 2025
  (wet->drying, fast trend). Testing anchor variants (median5 + field trend, last lap).
* In-race residual bias correction (window 20 field laps, lam .25): -0.0048 s dev; optional.
* Intervals (sequential split-conformal, 4 difficulty bins): 80% cov .812 width 1.15 s;
  90% cov .903 width 1.77 s; worst race .46/.58. Live-MAD scaling narrows median width
  (0.99 s) at same coverage; worst race unchanged (bias, not spread).
* predictor.py (train/load/predict with ranges) + live-truncation parity test: 193 rows, 0 mismatches.
* acquire_late2026.py written (V3 parser sha verified) for Las Vegas/Qatar/Abu Dhabi.
* Queued (detached): grid4 v4b car-ahead configs -> grid5 anchor variants -> horizon_dev (1-10 laps).

### 2026-11-19 00:27
* v4b (car-ahead feats) 0.4100; v4b_it900 0.4083; v4b_it1400_lr025 0.4075.
* Anchor variants (450 it): base last 0.3946 (beats last_clean in 29/29 races, fixes Spa/Silverstone
  drying), median5+field 0.4000, +0.5 field 0.4009. Gain is from trend races; dry races ~equal.
* v4b_base_last_it1400: 0.39217 / median .2296 / rmse .943  -> SELECTED.
* In-race bias correction on last-anchor model: +0.0019 only -> dropped.
* Horizon (1-10 laps, median5 anchor): h1 .430, h5 .562, h10 .664 vs last .476/.689/.838;
  10-lap cumulative 4.25 s vs 5.44 s (12,113 windows, 27 races). Last-anchor horizon running.
* tests/test_v4_features.py (3 tests) pass; final_2026.py --dryrun passes end to end.
* frozen_recipe.json written (sha256 A63DFE64...). run_final.ps1 launched detached; it waits
  for horizon_last to finish, then runs final_2026.py ONCE -> v4/final/receipt.json, final_2026.log.
* Horizon last-anchor: h1 .409 h5 .545 h10 .646; cum10 4.01 vs 5.44 s.

### 2026-11-19 00:44 — V4 FINAL 2026 (one shot) DONE
* V4 0.4840 (median .2767) vs last_clean 0.5919, V3 native 0.6009, V3 blend 0.6029.
  diff vs last_clean -0.1079 [-0.1316,-0.0855]; vs V3 -0.1169 [-0.2590,-0.0424]. DECISION: improvement.
* Static (no 2026 refits) 0.4864. Beats last_clean in 18/19 races (Spa 2026 tie).
* Intervals under-cover on 2026: 80% -> .757, 90% -> .870. V5 target.
* 2026 is now DEVELOPMENT data for V5. Next untouched test = late-2026 races (score_late2026.py).

### 2026-11-19 01:55 — V5 development (48 races: 29 orig + 19 2026; 33,240 targets; 450 it unless noted)
* ctrl .4223 (2026 .4906); trend .4191 (.4823); era .4226; hl120 .4301; hl365 .4245; trend_era .4196;
  trend_ratio .7113 (implementation/optimisation problem, NOT investigated; dropped);
  trend_l2_3 .4180 (.4811); trend_l2_30 .4206; trend_drv .4188; trend_it1400 .4156 (.4772).
* Intervals: live blend (window 100, weight .7, widen only) -> 2026 cov 80.4%/89.8%; dev 84%/92%.
  Implemented in predictor.predict. Fixed V4 ranges were 75.7%/87.0% on 2026.
* Feature importance (V4): resid_last_vs_med5, laps_since_clean, stint_lap, humidity, tyre_age, field_rel_pace_w3...
* predictor parity incl. trend features: 193 rows, 0 mismatches. PROTOCOL_V5.md, score_late2026.py,
  train_production.py written. Running: trend_l2_1, trend_l2_3_it1400 (grid_d).

### 2026-11-19 02:35 — V5 FROZEN
* trend_l2_1 .4177; trend_l2_3_it1400 .4151 (orig29 .3896, 2026 .4778) -> SELECTED (frozen_recipe_v5.json).
* Ratio target failure explained: MAE leaf steps don't scale with target; percent-scaled ratio
  works (.4198) but loses to seconds (.4180). Dropped.
* Horizon on 48 races: v4b_last cum10 4.273, V5 feats 4.242 vs last 5.652 (15,171 windows).
  NOTE: horizon.py had l2 hard-coded to 10, so the "v5_last_l2_3" horizon run used l2 10; fixed in
  code, production stint model uses l2 10 (= validated). Only that description field in
  frozen_recipe_v5.json was edited after freezing; the next-lap config is unchanged.
* Queued: v4frozen_1seed on 48-race dev (V4 vs V5 same seed), then train_production (models/v5).

### 2026-11-19 02:50
* Same-seed 48-race dev: V4 recipe .4188 (2026 .4844) vs V5 .4151 (2026 .4778).
  V5-V4 race bootstrap: all [-.0055,-.0020]; 2026 [-.0091,-.0043]; V5 better in 37/48 races.
  (Selected on these races -> optimistic; untouched check = late-2026.)
* V6 candidate: earlier-lap sector times + speed traps from raw OpenF1 laps (v6.py); coverage
  85-99%; brute-force causality 900 values, 0 mismatches. Queued "tel" (450 it) after production.
* README.md (v4), PROJECT_GUIDE.md update banner written.

### 2026-11-19 03:40 — V6 FROZEN (primary)
* tel (450) .41596; tel_it1400 .41241 (orig .38701, 2026 .47494). V6-V5 bootstrap all
  [-.0041,-.0009], 2026 [-.0068,+.0029]; better in 40/48 races -> frozen_recipe_v6.json.
* Stint model with V6 features: cum10 4.23 (V5 4.242, V4b 4.273; last 5.652).
* Production models trained on all 90 races: models/v5 and models/v6 (3 seeds + stint + calibration n=33,240).
* Parity incl. V6 features 193/0; unit tests extended to trend + telemetry (3 pass);
  score_late2026 --dryrun OK; example_replay OK with models/v6.
* Diagnostics: 2026 extra error spread across all states (energy-management noise); early-stint
  (3-5 laps) 0.65 vs 0.44; Kuala Lumpur optimistic bias +0.18.
* Running: V7 road-relative straight-line speed screen ("road"); full test suite in background.
* V7 "road" (450): .41594 vs tel .41596 -> no gain, dropped.
* 03:45 running: tel_lr015_it2500 (GPU), sklearn HGB second family for blending (CPU), full tests.

### 2026-11-19 04:25 — V6E FROZEN (production default)
* Full test suite: 730 passed (727 Codex + 3 new), 11:49.
* HGB alone .41382; blend with V6 CatBoost: w.2 .41050, w.3 .40999, w.5 .40990 (2026 .47178);
  blend30-V6 bootstrap [-.0037,-.0011]. Chosen plain 50/50 -> frozen_recipe_v6e.json.
* tel_lr015_it2500 .41186 (vs .41241): not adopted.
* V6E ranges (live blend) on dev: 2026 80.8% / 90.3% (width 1.40 / 2.12 s); 2024-25 84% / 92%.
* Pit-stop loss: 1,963 green stops; per-circuit shrunk median walk-forward MAE 3.21 s vs global
  3.50 s; table pit_loss_by_circuit.csv (Spa 17.1 ... Monza 24.8, Lusail 26.5).
* v4lib.fit_predict supports hgb_weight; predictor saves/loads HGB; score_late2026 --dryrun OK for V6E.
* Production V6E training launched (models/v6e).

### 2026-11-19 05:05 — V6E3 FROZEN (production default)
* Production V6E done + smoke OK. HGB variants: it1200 alone .41283 (blend50 .40939); leaf64 alone
  .41250, 2026 .46917 (blend50 .40932, 2026 .46780).
* MLP (torch, 256-128, L1, 25 epochs) alone .42554; v6e + 25% mlp .40780 ([-.0034,-.0009]).
* V6E3 = .375 CatBoost + .375 HGB leaf64 + .25 MLP: .40737 (orig .38335, 2026 .46647);
  vs V6E [-.0047,-.0006]. Ranges 2026 80.8%/90.4%. MLP library port == dev script on 6 races.
* frozen_recipe_v6e3.json; production training launched (models/v6e3).

### 2026-11-19 05:55 — V8E3 FROZEN (production default)
* V6E3 production done; predictor round-trip test added (tests/test_v4_predictor.py) - it caught a
  bool-feature crash in HGB/MLP preprocessing (fixed: numeric cast to float; trained models unaffected).
* V8 fresh-tyre features (v8.py): stint_clean_n, stint_last_vs_anchor, field_pit_gain(_n).
  Parity 193/0; unit tests 4 pass. CatBoost 450: .4145 (orig .38843, 2026 .47865).
  fresh_it1400 .41032 (2026 .47157); HGB leaf64 fresh .41216 (2026 .4764, worse); MLP fresh .42360.
* V8E3 (.375/.375/.25 all-fresh) .40529 (orig .38106, 2026 .46489, median .2342) vs V6E3 .40737:
  bootstrap [-.0046,+.0001] (2026 [-.0057,+.0027]). Frozen as default; V6E3 kept in head-to-head.
* V8E3 ranges 2026 80.7%/90.3%. Stint model in models/v8e3 includes V8 feats; validated at 06:20:
  cum10 4.148 (V6 feats 4.23), h1 .4276 (2026 .4916) -> docs point to models/v8e3/stint.
* Production V8E3 trained; example + score_late2026 --dryrun OK for V8E3/V6E3/V4 (dry run caught
  score_late2026 building only V6 features -> fixed to v8.build_v8).
* score_new_races.ps1 + late2026_summary.py: one-command download + score all recipes + table.
* 06:27 final full test suite: 731 passed (727 Codex + 4 V4).
* V8E3 beats last_clean in 48/48 dev races (19/19 in 2026); bootstrap vs last [-.117,-.092].
* 06:28 running: MLP seed-averaging check (seeds 42, 73) to estimate production (3-seed) quality.

### 2026-11-19 06:42 - end of overnight session
* MLP 3-seed check: MLP alone .42083 (1 seed .42360); V8E3 with 3-seed MLP .40504 (2026 .46437)
  vs .40529 with 1 seed -> production (3 seeds) expected slightly better than its dev number.
* Frozen recipe SHA-256 (recorded before any late-2026 race data exists):
  a63dfe64b10531ad7b74c5182beeeef25d24b957374b2c926a4c6040d8e40bea  frozen_recipe.json
  92ab29ac57bfd894697de3ba729d4e852ceefba28a054219737255f818233509  frozen_recipe_v5.json
  7daa99edf74e83056954d2c56ffc4d770598876224f3489c0ffe14d0189270af  frozen_recipe_v6.json
  ba99d9c5e004714205f3b4a479bbdbaee4e7671c5c67d55178b8c2bbc1ed9ec3  frozen_recipe_v6e.json
  59b6c1b181b71bdacc49ed2af8c70bd09d16ca143147272a0d759224a1932427  frozen_recipe_v6e3.json
  8197613117a69494e333f9ae54f08fa04156b410d93be0b7ccb0274f60b004eb  frozen_recipe_v8e3.json
* Next: after each late-2026 race (+48 h) run v4\score_new_races.ps1.

### 2026-11-19 12:30 - V9E3 FROZEN (race-control features); automatic scoring scheduled
User (11:30): "yes you do it and also make it better" -> schedule the late-2026 scoring + improve.
* Scheduling: Windows task "Pitwall late-2026 scoring" runs v4\scheduled_score.ps1 daily 18:00 local
  2026-11-24 .. 2026-12-12 (idempotent; log v4\late2026_runs.log; test run OK: Las Vegas/Lusail/Yas
  Marina "waiting"). T3 report tasks (this thread) 2026-11-25, 12-02, 12-09 19:00 local.
* Error analysis of V8E3 dev predictions (err_analysis.py): blue flag for the driver in the 120 s before
  lap start: n 853, MAE 1.02 s, bias +0.5 s (too optimistic); first 30 s after a caution period:
  n 1052, MAE 0.76; stint laps 0-2 MAE 0.78-0.88; DRS disabled n 51 MAE 1.57.
* v9.py race-control features (blue_n_120, blue_n_race, since_blue, field_blue_60, since_caution_end,
  drs_on): coverage 88/88 sessions; causality brute-force 2400 values / 0 mismatches (messages
  truncated at lap start); live parity (predictor.features_from_raw with truncated messages) 193/0.
* Team-mate signal (OpenF1 drivers -> team; teammate_signal.py): corr(err, teammate resid - field resid)
  -0.005; any adjustment worsens MAE -> rejected (no team feature).
* Components (48-race dev, seed 17): CatBoost rc_it1400 .40589 (fresh_it1400 .41032); HGB v9 .40745
  (library control .41216 = earlier dev); MLP v9 .42594 vs control .42360 (worse); MLP count-only
  .42359 (= control) -> MLP keeps V8 features (new cfg key mlp_drop).
* V9E3 (same .375/.375/.25 weights, not re-tuned) .40170 (orig .37804, 2026 .45991) vs V8E3 .40529:
  bootstrap all [-.0059,-.0013], orig [-.0052,-.0009], 2026 [-.0108,+.0007]; better in 32/48 races.
  Gain sits in blue-flag laps (1.017 -> .853); post-caution laps .755 -> .772; other laps unchanged.
* Ranges (v9e3_blend): 2026 80.8% / 90.3% (width 1.37 / 2.05 s); 2024-25 84.1% / 92.2%.
* score_late2026.py now builds v9 features (superset); dry run: V9E3 .6557 on Interlagos (100 it);
  V8E3 and V4 dry-run results identical to before the change (.65996 / .69529).
* Stint model of V9E3 production keeps the V8 feature set (RC features validated for next lap only).
* frozen_recipe_v9e3.json SHA-256 (recorded before any late-2026 race data exists):
  72618ee96a195301d7f977912f6cded0600803c234ff1478ba700fe1713494d2  frozen_recipe_v9e3.json
  (status timestamp corrected 12:35 from a mistyped 13:05; hash above is after that fix; config unchanged)
* score_new_races.ps1 now scores V9E3 first, then V8E3, V6E3, V6E, V6, V5, V4.
* Running: production training models/v9e3 (all 90 races).

### 2026-11-19 14:20 - V9E3 production default
* models/v9e3 trained (3 CatBoost + HGB + 3 MLP seeds, calibration n 33,240; stint model on V8 features).
* hgb_fit now skips a feature column that is entirely missing in the training rows (sklearn binning
  crash, found by the new V9 predictor round-trip test on synthetic races; never occurs on real data).
* example_replay.py default -> models/v9e3 (runs OK, Interlagos 2026 at 45%).
* predictor.predict / predict_stint / features_from_raw accept race_control={session_key: messages}.
* Full test suite: 733 passed (727 Codex + 6 V4-V9), 12:00.
* Docs updated: README, V4_MODEL_CARD, OVERNIGHT_SUMMARY (midday update section).
* Next: nothing until Las Vegas is published; the scheduled task scores it automatically.


### 2026-11-23 19:30 - Las Vegas 2026 (11420): UNOFFICIAL early preview; retrain-after-race added
* User asked to check the model on Las Vegas (race 2026-11-22). The pre-registered rule scores a race
  only >48 h after it ends (Las Vegas: from ~2026-11-24 13:00 IST), so the official one-shot score is
  left to the scheduled task (11-24 18:00). This is a separate PREVIEW: v4/preview_late2026.py
  downloads into v4/preview/11420 (never the official dataset) and writes v4/late2026_preview/.
  All recipe SHAs verified against this log before running; no code changed since 11-19 14:20.
* OpenF1 already had the race: 989 laps, 710 clean targets, 21 drivers.
* Preview MAE: V9E3 0.4727, V8E3 0.4757, V4 0.4837; last_clean 0.5956, damped_drift 0.5508,
  median3 0.5586. V9E3 median error 0.320 (last_clean 0.394); beats last_clean on 60% of laps;
  errors > 1.5 s: 29 vs 59.
* No BLUE flag messages in the race_control feed yet (110 messages; earlier 2026 races ~13). Either
  none were shown or the feed is incomplete; blue features read zero (V9E3 behaves ~V8E3 there).
  The official 48 h download will show which.
* Weak spot: 23 laps starting <= 30 s after a caution ended: MAE 1.69 s, bias +1.68 s (cars much
  slower than predicted; Las Vegas cold-tyre restarts). Checked on the 48 dev races
  (v4/restart_check.py): no consistent bias (per-race mean -0.02 s, sd 1.14; 49% positive;
  Las Vegas 2024-25 restarts -0.25 s). Not a systematic flaw -> no model change.
* Option 2 implemented: train_production.py --with-late adds officially scored late-2026 races
  (training rows + their walk-forward predictions for range calibration). retrain_after_race.ps1
  trains models/v9e3_new, swaps it in only on success (old kept as models/v9e3_prev_<stamp>).
  scheduled_score.ps1 calls it after scoring. Frozen recipes are unchanged (retraining = same recipe,
  more data, exactly what the walk-forward protocol already does per race).
* Tested --with-late end to end on the PREVIEW data (env overrides PITWALL_LATE_PRED_DIR /
  PITWALL_LATE_LAPS, test only): 91 races, calibration n 33,950 (= 33,240 + 710), next-lap + stint
  trained, replay OK. Output v4/preview/models_v9e3_plus_lv (test copy, not production). First
  attempt hit a transient CatBoost CUDA out-of-memory (GPU in use elsewhere); rerun fine. A failure
  in the scheduled run is safe: unscored races are retried next day, production model only swapped
  after a successful train.
* Production models/v9e3 unchanged (90 races) until the official Las Vegas score exists.

### 2026-11-23 21:30 - "do all": ranges, strategy helper, race simulator, live runner, replay page, V10 started
* Ranges on the Las Vegas preview (production method, preview_ranges.py): 80% range held 81.5%, 90% range
  91.1% (historical-only quantiles: 78.5% / 89.9%). On target.
* Strategy building blocks (strategy.py): 1,946 green-flag stops, 18,258 fresh-tyre target laps.
  Fresh-tyre gain on new-stint lap j vs pre-stop pace, walk-forward from race 31: fitted HGB 0.682 s,
  per-j median 0.684 s, zero 1.278 s; 2026: HGB 0.851, per-j median 0.800 -> tool uses per-j median.
  Undercut backtest (undercut_variants.py; 270 real pairs, A within 3.5 s behind B pits 1-4 laps earlier):
  gap after both stops MAE / position call right: hold 3.85 s / 59%, naive 3.74 / 67%, per-j median
  3.36 / 72% (2026: 74%), + B tyre-wear term 3.35 / 70% (no gain, not used).
* strategy_tool.py: pit-now-vs-later over 12 laps (stint model for old tyres, circuit pit loss, fresh gain),
  rejoin position, undercut on the car ahead. Safety-car aware: if a published lap in the last 2 min was
  neutralized, pitting now uses the SC/yellow relative pit loss (sc_pitloss.py: 679 stops, loss vs cars
  staying out on the same laps median 20.9 s = 0.95 x circuit green loss; the gain of an SC stop is the
  bunching at the restart, which is not modelled - the tool says so). Las Vegas lap 19, NOR: pit now best
  (did pit lap 19 under SC, finished P2).
* racesim.py: Monte Carlo to the flag from causal inputs only (no ML models, parameters from earlier races).
  Backtest 2024-26 at 25/50/75 % distance (175 moments). Settings chosen on 2024-25 only:
  s3_shr3_pass25 (pace = median of last 8 clean laps, differences shrunk x0.3, per-run pace sd 0.2,
  pass needs 2.5 s/lap advantage). 2026 check: finishing-order error 1.90 / 1.67 / 1.43 positions vs
  "current order + owed stops" 2.03 / 1.50 / 1.10; winner log-prob -1.89 / -1.18 / -0.87 vs historical
  win rate by position -1.64 / -1.50 / -1.16. -> win/podium odds useful from half distance; expected
  finishing order is not better than the simple rule from half distance.
* live_runner.py: --replay <key> (archived race as if live) or --openf1 <key> (REST polling; live sessions
  need a paid OpenF1 account, token in OPENF1_TOKEN; OpenF1's form says live car_data/location/intervals
  feeds are currently unavailable). Replay of Las Vegas: 217 clean laps, MAE 0.437 s, 80% range 84.8%.
* Replay page (replay_page/template.html + build.py + export_replay_data.py) published as a private
  artifact: https://claude.ai/artifact/Rm577cfERCcKxiHf4EJHws
* V10 (car telemetry): fetch_car_data.py downloading OpenF1 car_data for the 91 dev races (Qatar / Abu Dhabi
  2026 blocked in code). ~0.5 MB per driver-race as zstd parquet. From ~21:10 OpenF1 responses slowed to
  100-190 s (rate limiting or load); resumable. v10.py: per-lap top speed, full-throttle share,
  lift-and-coast share, clipping share (speed falling at full throttle in top gear), brake share, mean
  speed; features = last clean lap vs median of 5, field-relative medians. v10_components.py ready.
  V10 must be frozen before Qatar data is downloaded (~Dec 1) or it is not tested on Qatar.

### 2026-11-23 22:30 - Noise floor (task 5) and FastF1 (task 4: blocked)
* noise_floor.py, 48 dev races, same learner (sklearn HGB, V9 features) with HINDSIGHT features that no
  forecast can have (driver's next clean lap; mean of previous+next; field's residual on the same lap):
  MAE all / 2024-25 / 2026: last-clean 0.510 / 0.476 / 0.592; HGB causal 0.4075 / 0.383 / 0.467;
  V9E3 0.4017 / 0.378 / 0.460; HGB hindsight 0.3245 / 0.304 / 0.374. Two-sided smoother (mean of previous
  and next clean laps; subset with both) 0.317 vs V9E3 0.360 on the same subset. Median abs error V9E3
  0.235 vs hindsight 0.177.
  -> V9E3 has closed ~58% of the gap between "repeat last clean lap" and a model that sees the future.
  Even with that future information ~0.32 s per lap remains (lap-to-lap execution, traffic, timing noise),
  and the most any causal model could still gain is < 0.08 s; realistic further gains are hundredths.
* FastF1 3.9.2 installed in a separate venv (work/fastf1-venv; main venv untouched). fastf1_adapter.py
  written (FastF1 -> OpenF1-shaped endpoints -> unchanged V3 parser). Blocked: F1 moved the live-timing
  archive behind sign-in; FastF1 now needs an F1 account with an ACTIVE F1 TV subscription
  (fastf1/internals/f1account: "An active F1TV subscription is required"). Nothing was sent; waiting
  for the user's decision.

### 2026-11-26 20:40 - Las Vegas 2026 OFFICIAL scores; restarts
* The daily task missed 11-24 and 11-25 18:00 (machine off); a catch-up run at 11-25 20:33 was killed by a
  reboot at 20:50 before any score was written; rerun by hand at 20:52 (same script). Official data
  sha d245ce4663d1 = identical to the 11-23 preview (still no blue-flag messages). Scored once each
  (late2026/<recipe>/11420.json, trained on all earlier races):
  V9E3 0.4727 | V8E3 0.4757 | V6E3 0.4808 | V4 0.4837 | V6E 0.4840 | V5 0.4884 | V6 0.4906
  references: damped_drift 0.5508, median3 0.5586, median5 0.5762, last_clean 0.5956, mean10 0.7038.
  Every recipe beats every reference; the current default V9E3 is best. One race: differences of
  < 0.02 s between recipes are within noise.
* Retrain-after-race started (models/v9e3_new) but was killed by the next shutdown; models/v9e3 is
  unchanged (90 races). It reruns with the next daily task (11-27 18:00) or by hand.
* car_data download and V10 pipeline were killed twice by shutdowns/reboots (11-23 ~22:15, 11-25 ~21:20);
  both are resumable/restartable and were restarted 11-26 20:30 (download at 1,318 / 1,854).

### 2026-11-26 22:09 - V10 (car telemetry): pre-registered V10E3 NOT adopted; V10C frozen as an extra candidate
* car_data download complete (1,854 driver-races, 0 missing). v10 features built (2023-25: 328 s; 2026: 96 s).
* 48-race dev walk-forward, single seed 17, same races/targets as V9E3 (v10_decide.py reproduces V9E3
  0.40170 / 0.37804 / 0.45991):
  CatBoost  V9 0.40589 -> V10 0.40011 (2024-25 0.38123 -> 0.37687; 2026 0.46657 -> 0.45730)
  HGB       V9 0.40745 -> V10 0.40629
  MLP       V8 0.42360 -> V10 0.42453 (worse; as with the race-control features)
  V10E3 (.375 cb10 + .375 hgb10 + .25 mlp8) 0.40133; vs V9E3 -0.00037, race bootstrap 95% [-0.0015, +0.0007],
  26/48 races better; 2026 -0.00147 [-0.0040, +0.0009]; 2024-25 +0.00008.
  -> pre-registered rule NOT met: V9E3 stays the production default.
* Information-only (picked after seeing results, so optimistic): more CatBoost weight helps; CatBoost-V10
  alone vs V9E3 -0.00158 [-0.0027, -0.0006], 33/48 races better (weights .75/.125/.125: -0.00138).
  Frozen as candidate V10C (CatBoost alone + telemetry, 3 seeds), to be judged ONLY on Qatar and Abu Dhabi
  2026. Las Vegas is excluded from its test (exclude_late_races [11420]; seen before freezing).
  Checked before freezing: no 11428 data anywhere (late dataset sessions = [11420]; no car_data/11428).
  Dry run OK (Interlagos stand-in, 100 iterations CPU).
* frozen_recipe_v10c.json SHA-256: effa9a9ee2e20fcf35c830972dc8b17a4cbf8c66a34e46305089410ee40379e1
* score_late2026.py: v10.build_v10 for recipes using telemetry features (older recipes keep the V9 path;
  V9E3 rerun prints "already scored"); refuses to score a telemetry recipe until car_data exists for every
  driver of each late race (no NaN-frozen cache); honours exclude_late_races.
  fetch_car_data.py --late fetches car_data for acquired late races (scoring use only, after this freeze).
* Production retrain with Las Vegas: done by the catch-up run of the daily task on 2026-11-26 ~20:30-20:50
  (models/v9e3: 91 races, calibration n 33,950; previous model kept as models/v9e3_prev_20261126_2050);
  finished before the V10 CatBoost run started (21:15), so no GPU overlap. Smoke test (example_replay) OK.
* Las Vegas extra check (not a test for V10C): CatBoost v9 0.4736 -> v10 0.4705; HGB 0.4732 -> 0.4719.
* The machine was off at 18:00 on 11-24/25/26, so the daily task moved to 21:00 (2026-11-27 .. 12-12,
  catch-up still enabled). Qatar is eligible ~2026-12-01 20:00 IST, Abu Dhabi ~12-08 20:00 IST.
* score_new_races.ps1 now runs fetch_car_data.py --late after acquiring and scores V10C right after V9E3.

### 2026-11-26 22:20 - Late-2026 head-to-head report (Las Vegas report task, delayed: machine was off at 11-25 19:00)
* Published and scored so far: Las Vegas only (11420; Qatar races 11-29, Abu Dhabi 12-06). Nothing pending,
  so score_new_races.ps1 was not run. late2026_summary.py (pooled = Las Vegas):
  V9E3 0.4727 | V8E3 0.4757 | V6E3 0.4808 | V4 0.4837 | V6E 0.4840 | V5 0.4884 | V6 0.4906
  repeat last clean lap 0.5956; damped drift 0.5508; median3 0.5586; median5 0.5762; mean10 0.7038.
* V3 (Codex) is not scored on late-2026 races: its frozen predictions exist only for the 19 reserved 2026
  races (0.601 there vs 0.592 for last-clean, i.e. worse than the baseline). Not recomputed (read-only report).
* V9E3 beats V8E3 (-0.0030 s) and V4 (-0.0110 s) on this race; ONE race (710 laps) - not evidence yet.

### 2026-11-27 15:37 - Timing artefact found; Task B (forecast at lap start + 1 s) frozen as V10C-B
User: "can you work on it more".
* gap_analysis.py (V10C dev predictions vs the hindsight model): excess error spread widely (2024-25 68%,
  stint laps 0-3 ~15%, post-caution ~7%, Spa 2025 / Monaco 2024 / Interlagos 2026 worst). Model misses are
  autocorrelated per driver (lag-1 corr 0.23).
* stage2_dev.py ("correct with the driver's own last miss"): first run -0.016 s, 40/43 races - TOO GOOD; leak
  check (stage2_leakcheck.py) showed it used the previous lap's time although the protocol counts it as
  unpublished in ~50% of rows. Rerun with strict publication timing: -0.0002 [-0.0010, +0.0005] -> dead, dropped.
* Root cause (timing_upside.py): forecast cutoff = target lap's date_start; a lap counts as published at its own
  date_start + duration. End of lap n-1 and start of lap n are the same line crossing but differ by +-1 ms of
  archive rounding, so prior_clean_last is the previous lap in only 50.0% of consecutive rows; otherwise the
  forecast is silently two laps ahead. V10C dev MAE: rows with previous lap 0.336, rows without 0.413.
  This is inherited from the V3 contract (forecast.build_features) and affects every Task-A number (all
  recipes and references alike; comparisons within Task A stay valid).
* Task B (taskb.py): lap-feed data published up to lap start + 1.0 s usable (own/other laps, sectors, speed
  traps, car-telemetry lap summaries); race control / intervals / weather keep the lap-start cutoff. Same
  feature code on an archive copy with available_at and lap_end_time 1 s earlier. Checks: anchor = previous
  lap in 99.94% of consecutive rows; laps_since_clean >= 1 (current lap never used); all 33,240 Task-A dev
  rows present (+374 rows that reach 3 clean laps one lap sooner, excluded from comparisons).
* 48-race dev walk-forward, seed 17, same 33,240 laps (taskb_components.py, taskb_decide.py):
  references under Task B: last_clean 0.4523 (Task A 0.5097), median3 0.4981, damped_drift 0.5375.
  CatBoost+tel B 0.36746 (2024-25 0.34341, 2026 0.42665) | HGB+tel B 0.37237 | MLP B 0.38910 | E3 blend B 0.36887.
  CatBoost B - same model Task A (0.40011): -0.0327 [-0.0452, -0.0242], 48/48 races; vs V9E3 Task A -0.0342,
  48/48; vs Task-B last_clean -0.0849 [-0.0947, -0.0748], 47/48 (2026 19/19).
  No-leak control: rows where Task A already had the previous lap: 0.3890 (A) vs 0.3882 (B) - gain is only
  where the timing differs. Blend - CatBoost +0.0014 [0.0001, 0.0032] -> CatBoost alone selected.
* frozen_recipe_v10c_b.json (V10C config, seeds 17/42/73, timing tol 1.0 s, exclude Las Vegas). Checked before
  freezing: no Qatar data (late2026 = Las Vegas only, no car_data/11428). score_late2026_taskb.py (writes
  late2026_taskb/, refuses without car_data, honours exclude list); dry run OK (Interlagos stand-in, 100 it CPU:
  0.621 vs Task-B last_clean 0.680). score_new_races.ps1 runs it after the Task-A recipes and prints a Task-B table;
  late2026_summary.py adds a pooled-on-common-races column when recipes cover different races.
  SHA-256: 502df79cc370cea52778c2520e8d79933c2d65d8d34661ffce688c402e4e83a2  frozen_recipe_v10c_b.json
* Production default unchanged (V9E3, Task A). Note: live_runner/predictor use the same lap-start cutoff, so live
  forecasts also drop a just-finished lap half the time; switching live use to Task B waits for the untouched test.
* 16:40 taskb_inference_only.py (V10C config trained on Task-A features, applied to Task-B features of each dev
  race): 0.37224 vs A->A 0.40011 and B->B 0.36746. Existing models get ~85% of the gain from the timing fix
  alone -> the live runner could switch to a +1 s cutoff without retraining (not done; user decision).

### 2026-11-29 20:45 - Opt-in Task-B timing for the live tools (default unchanged)
* No new recipe: Qatar race starts ~21:30 IST today, too close to develop + freeze anything. Overnight scheduled
  run (11-29 03:46) exercised score_late2026_taskb.py end to end (built Task-B features for Las Vegas, skipped it).
* predictor.predict(..., cutoff_tol=0.0) and live_runner.py --cutoff-tol (default 0 = original lap-start cutoff;
  1.0 = Task B: lap-feed publication times moved 1 s earlier, as taskb.py). tests: 6 passed.
* replay_tol_check.py: Las Vegas 2026 frozen every 20 s of race time, model models/v9e3_prev_20261126_2050 (90
  races, Las Vegas NOT in training), same 708 clean laps: tol 0 MAE 0.4740, 80% hit 0.812; tol 1 MAE 0.4665,
  80% hit 0.816 (width 1.47 s both). Gain 0.0075 s, inside the dev per-race spread of the inference-only gain
  (median -0.021, quartiles -0.031 / -0.012, 47 of 48 races <= +0.001; Las Vegas is not a test).

### 2026-11-29 22:15 - Qatar 2026 race live: live forecasts not possible; unofficial preview queued
* OpenF1 returns 401 during a live session without a paid key ("Global API access (including past sessions)
  is restricted to authenticated users until the session ends"); OPENF1_TOKEN is not set, so
  live_runner --openf1 cannot run. No credentials entered.
* qatar_preview_watch.ps1 (detached) polls every 5 min until OpenF1 unlocks, checks the latest session is
  a Race, waits 30 min, then runs preview_late2026.py (V9E3, V8E3, V4) into v4/preview/<key> and
  late2026_preview/. UNOFFICIAL, never counted; official scoring stays with the scheduled task (48 h rule).
  Log: qatar_preview.log, qatar_preview_py.log.

### 2026-11-29 22:45 - F1 TV sign-in works; Qatar live feed being recorded (from ~lap 35 onward)
* User supplied F1 TV credentials via the secure prompt; FastF1 3.9.2 password sign-in succeeded on the 3rd
  attempt (first two rejected by F1). Credential files deleted; only FastF1's own token is stored
  (expires 2026-12-03 17:11 UTC -> one more sign-in needed before Abu Dhabi).
* Recorder: fastf1-venv `python -m fastf1.livetiming save v4/live_fastf1/qatar2026_race.txt` started 22:41 IST
  (stops itself 5 min after the feed goes quiet). The F1 static archive does not serve the race while it runs
  (session load fails), so no lap history before 22:41 is available live -> no live forecasts for Qatar.
* Use of the recording: real publication times of each lap in the live feed (tests the Task B 1 s assumption)
  and a test bed for a FastF1-live -> V3 parser -> predictor pipeline, to run from lights out at Abu Dhabi.

### 2026-11-29 23:45 - FastF1 unblocked: adapter validated, live F1-feed path, 2018-2022 history (V11 dev started)
* fastf1_adapter.py fixed: FastF1 sets t0_date only with telemetry -> t0 = median(Heartbeat Utc - stream
  offset) - 2.07 s. Heartbeat minus telemetry t0: 2.072 (2023 R1), 2.066 (2020 R8), 2.073 (2022 R12),
  2.053 (2024 R6), 2.040 (2025 R20), 2.096 (2019 R3), 1.897 (2019 R15), 2.080 (2021 R10); 2018 heartbeat
  is broken (off by ~100 days) -> telemetry t0 used automatically when |t0 - schedule| > 24 h.
  Timestamps written in one fixed format (us) - mixed ns/us strings break the V3 parser's as-of joins.
* Validation vs OpenF1, 2023 Bahrain, both through the unchanged V3 parser (fastf1_compare.py; run before the
  2.07 s correction): 1,056/1,056 laps matched; lap times identical except 20 of 1,055 (>1 ms);
  clean-target agreement 99.8% (2 laps); compound / tyre age / pit-out / neutralised 100%; date_start
  offset 1.93 s before the t0 correction (-0.15 s after).
* Live path: make_pseudo_recording.py rebuilds a finished race as a live-timing recording (static archive,
  t0 + offset); live_fastf1_convert.py (fastf1-venv) converts a (growing) recording, cut at --until, adds the
  in-progress lap per running car; live_runner.py --fastf1 <rec> --year --event [--fastf1-replay]
  [--save-forecasts]. Also fixed for both live feeds: sector/speed columns are now passed from the laps
  endpoint (v6 otherwise looked them up in the archive -> KeyError live). Las Vegas pseudo-live vs OpenF1
  (cut 04:30 UTC): 335 rows matched, lap starts -0.22 s median (|diff| < 1 s for all), one driver's
  tyres differ (car 30 after a lap-1 stop: FastF1 MEDIUM, OpenF1 SOFT). ~35 s per live step.
* 2018-2022 via FastF1: 103 races converted (2018 R14 failed), v11_dataset.py -> 100 races, 109,711 rows,
  72,421 clean targets (skipped 2018002: no clock; 2021012: too few laps).
* PRE-REGISTERED before any result (v11_dev.py): same 48 dev races, Task B timing, V10C-B shape (seed 17),
  extra races added to every training set only; dev-race features unchanged (extra races get their own
  era counter). Compare with dev_v5/taskb_cb_v10.parquet. Adopt only if the paired whole-race 95%
  interval of (V11 - cbB) < 0 AND the 2026 races are not worse. If adopted, freeze before Abu Dhabi
  (2026-12-06) data exists; Qatar cannot be used (already raced).

### 2026-11-30 01:05 - PARSER BUG: 2026 "VSC ENDING" wording never ends a VSC (V3 parser)
* Found on the Qatar preview: only 113 targets; every lap from lap 11 (VSC) to the flag was neutralised.
  Race control 2026 writes "VSC DEPLOYED"/"VSC ENDING"; the V3 parser (data.py control_history) accepts the
  short DEPLOYED form but only "VIRTUAL SAFETY CAR ENDING" for ending, so the VSC stays open to the end of
  the race. Scan of all raw race_control: every 2018-2025 race uses the long form; 14 2026 races + Qatar use
  the short form. Not a leak: affected laps were dropped (labels AND clean history), never mislabelled clean.
* vsc_impact.py: 2026 clean laps 11,138 -> 19,270 with the shim (14 races change; 11396 had 0 clean laps ->
  931; Qatar 189 -> 1,013). So the 2026 numbers so far (V4 one-shot, dev 2026 columns) are on ~60% of laps,
  mostly before the first VSC, and 2026 training data was cut the same way. 2024-25 are unaffected.
  V9 since_caution_end has the same blind spot (uses control_history).
* parser_shim.py: rewrites "VSC ENDING" -> "VIRTUAL SAFETY CAR ENDING" before the unchanged parser.
  build_vscfix.py: re-normalising without the shim reproduces the released 2026 v3 file exactly
  (0 differences); with it -> artifacts/datasets/season-2026-external-v3fix (10,949 -> 18,257 clean targets).
* Official late-2026 scoring is NOT changed (registered: V3 parser). It will score Qatar on its first ~10
  laps only. A clearly labelled secondary scoring with the shim is to be added alongside.
* PRE-REGISTERED (vscfix_dev.py), before running: Task B V10C-B shape on the 48 dev races with the fixed
  2026 data and fixed race-control features; kept unless clearly worse on the same rows as the original run
  (whole-race interval entirely > 0). Also reported on all fixed targets.

### 2026-11-30 00:57 - V11 (2018-2022 history via FastF1) dev result: PASS
* v11_dev.py (rule registered 23:45): 89 extra races used (11 of the 100 have 0 clean laps after parsing:
  2018006/007/019/021, 2019011, 2020009/014, 2021010/016, 2022007/018 - all-race neutralisation, cause not
  yet found; they simply add nothing), 67,422 extra eligible rows (dev-era rows 67,702).
* Same 33,614 rows: V11 0.36294 vs Task B cb 0.36817: -0.0052 s, 95% CI [-0.0075, -0.0028], better in
  39/48 races; 2024-25 -0.0052, 2026 -0.0053 -> PASS. Run time 62 min.
* Validation of FastF1 labels on a red-flag race (2023 Australia vs OpenF1): clean-target agreement 98.7%
  (5 clean only in FastF1, 8 only in OpenF1); tyre_age differs on 84% of rows there (red-flag tyre changes);
  2023 Bahrain 100%.
* Las Vegas full replay through the FastF1 live path (pseudo recording, 90-race model, cutoff_tol 1):
  0.4690 s vs 0.4668 s via OpenF1 on the same 716 laps; median |forecast difference| 0.008 s.
* Live latency (Qatar recording from lap 47, 221 laps): lap publication in the live feed - OpenF1 lap end:
  median 0.000 s, p05 -0.136, p95 +0.128, max +0.264 -> Task B's 1 s is safe (caveat: OpenF1 is derived
  from the same feed, so this is consistency, not physical latency).
* Qatar UNOFFICIAL preview (V3 parser, 113 targets = first ~10 laps, see parser bug): V9E3 0.2631,
  V8E3 0.2697, last_clean 0.2707, mean10 0.2123. Not meaningful at this size.

### 2026-11-30 02:00 - VSC fix + 2018-2022 history (vscfix_dev.py extra): kept
* Same 33,614 rows as the Task B cb run: 0.36253 vs 0.36817: -0.0056, 95% CI [-0.0079, -0.0032].
  2026 rows: 0.41988 vs 0.42661, CI [-0.0095, -0.0041], better in 15/19 races. (V11 without the fix: 0.36294;
  2026 -0.0053.) All fixed 2026 targets (16,984 laps, incl. after VSCs): 0.4226 vs repeat-last-clean 0.5359.
  Fix-only run (vscfix_dev.py, no extra history) follows (first attempt died of CUDA OOM because I ran a
  scorer test at the same time; rerun queued alone).
* score_late2026_vscfix.py (secondary scores, vscfix_scores/), score_late2026_v11.py (V11-type candidate,
  pins data SHAs; dry run on Interlagos OK), vscfix_data.py (late-race fixed copy, refuses unless the
  unshimmed re-normalisation reproduces the official file), all added to score_new_races.ps1 (additive).
* Live tools use the shim by default (all feeds: normalisation + messages); predictor tests 6/6 pass.
* live_race.ps1: race-day launcher (recorder + production runner + Task B runner, every forecast saved
  with its time). Abu Dhabi race 2026-12-06 13:00 UTC. FastF1 token expires 2026-12-03 -> sign in again.
* 11 FastF1 races with 0 clean laps: wet races / red flags (open SC), and 2018 races run on HYPERSOFT/
  ULTRASOFT/SUPERSOFT names, which the V3 rule `compound in {SOFT, MEDIUM, HARD}` treats as not dry. Coverage
  only (never mislabelled).

### 2026-11-30 02:15 - PRE-REGISTERED tuning check (one try): iterations 1400 -> 2800 with the larger data
* vscfix_dev.py extra iterations=2800 (lr 0.025 unchanged, seed 17). Adopt only if the whole-race interval of
  (2800 - 1400), same setup, all targets, is < 0. Otherwise the candidate keeps 1400. No other settings tried.

### 2026-11-30 02:37 - VSC fix alone (vscfix_dev.py): kept
* Same 33,614 rows: 0.36729 vs 0.36817: -0.0009, CI [-0.0018, -0.0002]; 2026 rows 0.42350 vs 0.42661,
  CI [-0.0059, -0.0008], better in 13/19. All fixed 2026 targets: 0.4269 (last clean 0.5359).
* Summary on the same rows: Task B cb 0.36817 -> + fix 0.36729 -> + history 0.36294 -> + both 0.36253.
* Live mode tested end to end (sim_live_feed.py: Las Vegas pseudo recording replayed into a growing file in
  real time, timestamps shifted to now; live_runner --fastf1 live mode, cutoff_tol 1, 90-race model):
  167 clean laps, 0.3766 vs 0.3742 via OpenF1 on the same laps, median |diff| 0.009 s; ~15 s per update,
  one update every ~35 s. (A first window at 30-45 min fell in the Las Vegas SC period: 0 clean laps, correct.)

### 2026-11-30 02:55 - Live-capable variant queued (no car telemetry)
* The telemetry candidate cannot run live (the FastF1 live path delivers no per-lap car-data summaries yet).
  vscfix_dev.py extra notel = same setup without the TEL10 columns (V9 features, CatBoost). Descriptive;
  used to (a) measure the cost of no telemetry, (b) calibrate ranges for train_live_v11.py -> models/v11_live
  (opt-in for live_runner with --cutoff-tol 1; production default unchanged).
* 03:00 secondary scorer check (score_late2026_vscfix.py, V9E3, Las Vegas): 710 targets (identical laps: no VSC
  in Las Vegas), V9E3 0.4660 vs official 0.4727 - the only change is the training data (2026 races with the
  laps after VSCs restored). One race; corroborates the dev result. Written to vscfix_scores/late2026/.

### 2026-11-30 03:40 - Tuning check result; V11B FROZEN
* iterations 2800 vs 1400 (same setup, all 40,856 targets): 0.37306 vs 0.37384, CI [-0.0012, -0.0004] -> adopted
  (rule registered 02:15). Same 33,614 rows: 0.36179 vs Task B cb 0.36817 (-0.0064, CI [-0.0086, -0.0040]);
  2026 rows 0.41891 vs 0.42661 (CI [-0.0106, -0.0047], 15/19 races). All fixed 2026 targets 0.4217
  (repeat last clean 0.5359).
* frozen_recipe_v11b.json FROZEN 2026-11-30 03:40, sha256
  8cde1ff0466f9fc10f74c4cd4f523e4f857a43e5979d9744bafe8dd9ae4c79c5. No Abu Dhabi (11436) data exists
  (race 2026-12-06 13:00 UTC). Test: Abu Dhabi only, score_late2026_v11.py (runs inside score_new_races.ps1);
  Las Vegas and Qatar excluded. Pins: extra history 02c65c10..., external fixed f0dbc582..., parser_shim aeceeda0....
  One race: descriptive. Abu Dhabi will also show V10C-B and the Task-A recipes on the same laps.

### 2026-11-30 04:25 - Live-capable variant (no telemetry, 1400 it): dev
* Same 33,614 rows: 0.36252 (with telemetry 0.36253) vs Task B cb 0.36817, CI [-0.0081, -0.0033]. 2026 rows
  0.42255 (with telemetry 0.41988), CI vs Task B cb [-0.0088, +0.0009], 13/19. All fixed 2026 targets 0.4243.
  -> Once the extra history and the fix are in, car telemetry adds ~nothing overall (slightly helps 2026).
  train_live_v11.py -> models/v11_live (calibrated on these residuals) running next.
* 04:42 stopped the V3 Qatar preview's V4 step (preview_late2026.py, stuck since ~00:50 holding GPU memory; likely contributed to the 01:00 CUDA OOM). V9E3/V8E3 preview results above stand; no V4 V3-preview for Qatar. models/v11_live trained (3 seeds, calibration n 40,856).

### 2026-11-30 04:50 - Qatar 2026 UNOFFICIAL full-race look (preview download + VSC shim; never counted)
* preview_vscfix.py -> vscfix_preview/: Qatar 937 targets (V3 parser: 113). V9E3 0.4204, V8E3 0.4359,
  V4 0.4498; last clean 0.5372, median3 0.5515, damped drift 0.6053. Las Vegas with fixed training data:
  V9E3 0.4657, V8E3 0.4692, V4 0.4800 (official V3: 0.4727 / 0.4757 / 0.4837).
* The V3-parser preview (V9E3 0.2631 vs last clean 0.2707 on 113 laps) was an artefact of scoring only laps 1-10.
* Telemetry recipes (V10C, V10C-B) not previewed: Qatar car data is fetched only by the official pipeline.

### 2026-11-30 05:05 - Night summary / state
* Frozen for Abu Dhabi: V11B (sha 8cde1ff0...). Scheduled pipeline (daily 21:00) scores official + Task B +
  secondary VSC-fix + V11B (Abu Dhabi only). T3 report prompts for 12-02 and 12-09 updated to include the
  VSC caveat, secondary scores, V11B and the live run.
* Race day (Abu Dhabi 12-06 13:00 UTC = 18:30 IST): sign in to FastF1 again (token expires 12-03), then
  `powershell -ExecutionPolicy Bypass -File v4\live_race.ps1 -Year 2026 -Event "Abu Dhabi" -Tag abudhabi2026`
  before ~17:45 IST: recorder + V9E3 (tol 0) + V9E3 (tol 1) + models/v11_live (tol 1), forecasts saved with times.
* Open user decisions: production default (V9E3, V3 data) vs Task B timing / v11_live; whether production
  retraining should use the VSC-fixed data; publishing.

### 2026-12-05 00:10 - Qatar 2026 (11428) head-to-head report (scored 2026-12-02 by the scheduled task)
* OFFICIAL (V3 parser, 113 targets = laps before the lap-11 VSC only; trained on 89 races because 11396 has
  0 clean laps under V3): V10C 0.2439, V6 0.2574, V5 0.2629, V9E3 0.2666, V4 0.2719, V6E3 0.2747, V6E 0.2768,
  V8E3 0.2790; last clean 0.2707, median3 0.2611, mean10 0.2123 (beats every recipe), damped drift 0.3729.
  Pooled Las Vegas + Qatar (V9E3..V4): V9E3 0.4444, V8E3 0.4487, V6E3 0.4525, V4 0.4546, V6E 0.4555, V5 0.4575,
  V6 0.4586 (Las Vegas dominates the pool). No old-V3 model score exists for late races (not in the scorer).
* Task B official: V10C-B 0.2195 (123 targets) vs last clean (B) 0.2463, mean10 0.2126.
* SECONDARY (VSC shim, full race, NOT the registered test; 937 targets, trained on 90 races): V10C 0.4150,
  V9E3 0.4204, V4 0.4499; last clean 0.5372, median3 0.5515, damped drift 0.6053. Task B secondary:
  V10C-B 0.3856 (947 targets) vs last clean (B) 0.4941. Las Vegas secondary: V9E3 0.4660, V4 0.4797.
* V9E3 vs V8E3: better on both races (LV 0.4727/0.4757, Qatar official 0.2666/0.2790). V9E3 vs V4: better on
  both (0.4727/0.4837, 0.2666/0.2719; secondary Qatar 0.4204/0.4499). Two races: descriptive only.
* V11B: Abu Dhabi only (Qatar excluded). Production v9e3 retrained incl. 11420 and 11428 (V3 data).

### 2026-12-05 00:40 - Showcase site + repo; live model retrained with official Qatar
* models/v11_live retrained (train_live_v11.py now uses the official fixed Qatar race instead of the preview
  copy): 3 seeds, calibration n 40,856; previous kept as models/v11_live_prev_20261130. Smoke test OK.
* site_export.py -> outputs/pitwall-github/site/data/site.json: late races from vscfix_scores (V9E3, models frozen
  before each race) with 80% ranges from intervals.sequential_intervals calibrated on earlier races only
  (coverage Las Vegas 79.2%, Qatar 77.8%), newest Task-B recipe per race (Qatar: V10C-B), and the 49 dev races
  walk-forward (V11B setup 0.3731 vs repeat last clean 0.4688, better in 49/49).
* outputs/pitwall-github: static site (docs/index.html for GitHub Pages; site/template.html + build.py),
  curated code (src/pitwall_bench, v4/*.py, frozen recipes, tests, docs), README, MIT licence (from the bench),
  git initialised and staged, NOT committed (no git identity configured) and NOT pushed. Private preview
  artifact: https://claude.ai/artifact/PXBvdyDzVdTqrg9hxU2H4W
* score_new_races.ps1 now refreshes the site data and rebuilds the page after scoring (local only).

### 2026-12-05 00:55 - Production default switched to models/v11_live (user: "use the best model")
* V11B (best dev, 0.3618) needs per-lap car telemetry, which the live path does not deliver, so the deployable
  best is models/v11_live: same recipe without telemetry (dev 0.3625 on the same rows; 180 training races,
  144,031 rows). live_runner default --model -> models/v11_live; predictor.predict(cutoff_tol=None) now uses the
  timing stored in the model's recipe (1.0 s for v11_live, 0 for V4-V9E3, so older callers are unchanged).
  live_race.ps1: runners = v11_live (production) + v9e3 (previous default, comparison). Strategy tools
  (strategy_tool, racesim, example_replay) keep models/v9e3 (they need its stint model). Tests 6/6 pass.
* PRE-REGISTERED (before running): vscfix_dev.py extra notel iterations=2800 vs the 1400 run (all targets);
  adopt for the live model only if the whole-race interval is < 0; then train_live_v11.py retrains with 2800 and
  the matching calibration and swaps it in (previous kept). Otherwise v11_live stays at 1400.
* 02:05 live-model 2800 check: vscfix_dev.py compared against the WRONG reference (telemetry 1400 run, bug: the
  notel tag was missing from the reference file name; fixed) and printed adopt_override false. Correct registered
  comparison (live2800_vs_live1400.json): notel 2800 0.37328 vs notel 1400 0.37389 on all 40,856 targets,
  CI [-0.0009, -0.0003], better in 38/49 races -> ADOPTED. Same rows as Task B cb: 0.36199 (1400: 0.36252);
  2026 rows 0.42197. Retraining models/v11_live with 2800 iterations + matching calibration.

### 2026-12-07 22:00 - Abu Dhabi 2026 (11436): V3 parser has NO clean laps; unofficial preview of the live models
* Repo pushed (user approved): https://github.com/shinzoxD/pitwall (public), Pages https://shinzoxd.github.io/pitwall/.
  The nightly site refresh rebuilds docs/ locally only; pushing stays manual.
* Abu Dhabi is still inside the pre-registered 48 h settle time (eligible from 2026-12-08 13:00 UTC); the
  scheduled task will make the official download. Live forecasting did not run (no F1 TV sign-in before the race).
* UNOFFICIAL preview download (v4/preview/11436, never read by the official scorers): race control has
  "VSC DEPLOYED" on lap 2 and "VSC ENDING" 41 s later (also laps 38-39). The registered V3 parser only knows
  "VIRTUAL SAFETY CAR ENDING", so it treats the race as neutralised from lap 2 to the flag: 0 clean laps
  (preview_late2026.py stops with "No rows with at least three clean completed historical laps").
  Expected official consequence: the V3-parser recipes have no Abu Dhabi targets (score_late2026.py skips an empty
  race without writing a file). The VSC-fix secondary scores and the V11B one-shot test (which includes the fix)
  are unaffected: 1,014 clean targets with the shim.
* preview_live_models.py (new; saved models as-is, VSC shim, each with its own recipe timing) -> live_preview/11436.json:
  models/v11_live (production, Task B) 0.2952 vs repeat last clean 0.3761 on 951 targets, 85.1% within 0.5 s;
  models/v9e3 (lap-start timing) 0.3172 vs 0.4324 on 940 targets. Not counted; not comparable across the two
  rows sets (different timing).

### 2026-12-07 22:06 - V12 work (candidate for 2027, to be frozen before the 2027 season opener) - PRE-REGISTERED
* Base = the live setup (Task B + 2018-2022 history + VSC fix, no telemetry, 2800 iterations; dev run
  dev_v5/vscfix_extra_notel_iterations2800_cb_v10.parquet, 0.37328 on all 40,856 targets of the 49 dev races).
* Check 1 (one try, value fixed before running): recency weighting, sample weight 0.5^(age_days / 730) (two-year
  half-life; v4lib.fit_predict half_life_days, never tried so far). Adopt for V12 only if the paired whole-race
  bootstrap interval (new - base, all targets) is entirely < 0.

### 2026-12-09 00:15 - Abu Dhabi 2026 (11436) OFFICIAL scoring (run by hand: the 12-08 21:00 task did not fire)
* Registered V3-parser recipes: NO targets (VSC on lap 2 written "VSC ENDING"; the race is neutralised to the
  flag for the V3 parser). score_late2026.py skips the empty race; no file written. As expected (22:00 entry).
* Secondary, VSC fix (Task A, 940 targets): V9E3 0.3143, V10C 0.3183, V4 0.3272; repeat last clean 0.4324.
* Task B, VSC fix (951 targets): V10C-B 0.2946; V11B (frozen 2026-11-30 03:40, its one test) 0.2945;
  repeat last clean 0.3761. One race: descriptive, as registered; V11B and V10C-B tie.
* Pooled late-2026 secondary (Las Vegas, Qatar, Abu Dhabi): V9E3 0.3944, V4 0.4135.
* site_export.py crashed on the missing V3 score file; now treats it as 0 official targets. Site refreshed
  (3 late races). models/v11_live retraining with Abu Dhabi (retrain_live_after_race.ps1).
* New: v4/replay_race.py (any OpenF1 race -> per-lap forecasts + self-contained HTML replay, honesty banner when
  the race is in the model's training data; reproduces live_preview 11436 exactly); repo CI workflow (tests run
  on CPU without data; torch optional).
* V12 data: artifacts/datasets/sprints-v12 (v4/build_sprints.py): 24 sprint races 2023-2026 (OpenF1, V3 parser +
  VSC shim), 5,343 Task-B eligible rows, no session overlap with any dataset.
* PRE-REGISTERED V12 check 2 (one try): add the sprints as TRAINING rows only (never targets; vscfix_dev.py
  "sprints"), otherwise identical to the base (live setup, 2800 it). Same rule as check 1: adopt only if the
  whole-race interval (new - base, all 40,856 targets) is entirely < 0 (v4/dev_compare.py, base file named
  explicitly). If both checks pass, one combined run must also pass the same rule against the base before V12
  is frozen; if only one passes, V12 = base + that one. Queue: v4/run_v12_queue.ps1 (sequential).
