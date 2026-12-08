# Pitwall

[![tests](https://github.com/shinzoxD/pitwall/actions/workflows/tests.yml/badge.svg)](https://github.com/shinzoxD/pitwall/actions/workflows/tests.yml)

**Forecasting every Formula 1 car's next lap time before it is driven, tested on races the model had never seen.**

![Race replay: timing tower and one driver's trace for the 2026 Qatar GP](docs/assets/replay-dark.png)

Pitwall predicts the lap time each car will do next, with an 80% range, from data available as the lap begins:
recent pace, tyre age and stint, the car ahead, the field's trend, blue flags and caution history. The same
pipeline runs on F1's live timing feed.

**[Open the interactive replay →](https://shinzoxd.github.io/pitwall/)** (GitHub Pages, `docs/`)

## Results

All numbers are out of sample. Development races are walk-forward: each race is forecast by a model trained
only on races that started before it. The 2026 races below were forecast by models **frozen before the race
was run**, with a SHA-256 fingerprint of each recipe written to the run log in advance.

| | Laps | Repeat last clean lap | Pitwall | Better by |
| --- | ---: | ---: | ---: | ---: |
| 49 development races (late 2024 – 2026) | 40,856 | 0.469 s | **0.373 s** | 20% · 49 of 49 races |
| Las Vegas GP 2026 (untouched) | 710 | 0.596 s | **0.466 s** | 22% |
| Qatar GP 2026 (untouched) | 937 | 0.537 s | **0.420 s** | 22% |
| Qatar GP 2026, newest model (forecast 1 s into the lap) | 947 | 0.494 s | **0.386 s** | 22% |
| Abu Dhabi GP 2026 (untouched) | 940 | 0.432 s | **0.314 s** | 27% |
| Abu Dhabi GP 2026, V11B (frozen for this race, forecast 1 s into the lap) | 951 | 0.376 s | **0.295 s** | 22% |

Error is the average absolute miss per green-flag lap. "Repeat last clean lap" is the obvious guess a race
engineer starts from. The 80% ranges contained the actual lap 79% (Las Vegas), 78% (Qatar) and 85% (Abu Dhabi)
of the time.

The 2026 rows use the VSC fix described below, which was found after the recipes were frozen: same frozen
recipes, corrected lap labels. The registered scores with the original parser are also kept: Las Vegas
0.473 s (unaffected by the bug), Qatar 0.267 s on only the 113 laps before the first VSC, and Abu Dhabi none:
a VSC on lap 2 meant the original parser kept zero laps.

The season finale (Abu Dhabi, 6 Dec 2026) was the one untouched test for the newest recipe, V11B
(`v4/frozen_recipe_v11b.json`, frozen 30 Nov 2026 03:40, sha256 `8cde1ff0…`): 0.295 s vs 0.376 s for
repeating the last clean lap. The previous Task-B recipe, V10C-B, scored 0.295 s on the same laps (a tie;
one race is descriptive, as registered).

**[Lap-by-lap replays of Las Vegas, Qatar and Abu Dhabi 2026 →](https://shinzoxd.github.io/pitwall/replays/)**:
every driver's every lap, each forecast by the production model as it was saved before that race, made with
`v4/replay_race.py` (see below).

## Bugs we caught

Most of the gains came from finding things that were quietly wrong:

- **Half the forecasts were secretly two laps ahead.** The end of one lap and the start of the next are the
  same line crossing, but the archive stores them about a millisecond apart, so in half of all cases the lap
  that had just finished counted as "not yet published". Issuing the forecast 1 s into the lap fixed it:
  0.400 s → 0.367 s on the same 48 races, better in all 48.
- **One renamed message hid 40% of the 2026 season.** Race control started writing `VSC ENDING` instead of
  `VIRTUAL SAFETY CAR ENDING`; the lap parser only knew the old wording, so every lap after a 2026 VSC was
  thrown away. A one-line shim (`v4/parser_shim.py`) restored 2026 clean laps from 11,138 to 19,270.
- **A gain that was not there.** A second-stage correction improved error by 0.016 s, but it used the previous
  lap's time a fraction of a second before it would have been published. With publication times enforced
  on every feature the gain went to zero.
- **More history beat more cleverness.** Adding 100 races from 2018–2022 (F1's timing archive via FastF1) did
  more than any new feature; after that, car telemetry added almost nothing.

The full lab notebook, including failed ideas, is in [`v4/RUN_LOG.md`](v4/RUN_LOG.md).

## How it works

1. **Feed.** Lap and sector times, tyres, pit stops, gaps and race-control messages from
   [OpenF1](https://openf1.org), or live from F1's timing feed through [FastF1](https://github.com/theOehrly/Fast-F1)
   (`v4/fastf1_adapter.py`, `v4/live_fastf1_convert.py`).
2. **Label.** `src/pitwall_bench/data.py` marks laps under safety car, VSC, yellow or red flags, pit laps and
   wet laps; only green-flag laps are forecast and scored.
3. **Features.** Own pace and trend, stint and tyre age, the car ahead (`v4/v4b.py`), sector and speed-trap
   trends (`v4/v6.py`), fresh-tyre effects (`v4/v8.py`), blue flags and caution history (`v4/v9.py`), per-lap
   car telemetry summaries (`v4/v10.py`). Every feature uses only data published before the forecast time.
4. **Model.** CatBoost, three seeds, predicting the change from the driver's recent pace (`v4/v4lib.py`).
5. **Range.** Binned conformal ranges from past misses in similar situations (`v4/intervals.py`).

Evaluation rules: walk-forward only; recipes frozen and fingerprinted before their test race; each race scored
once; changes kept only when a paired whole-race bootstrap (10,000 samples) puts the gain below zero and 2026
does not get worse.

## Repository

| Path | What |
| --- | --- |
| `docs/` | The static site (GitHub Pages). Built by `site/build.py` from `site/template.html` + `site/data/site.json` |
| `site/` | Site template, build script and exported data |
| `src/pitwall_bench/` | Data download and the lap parser / base features |
| `v4/` | Models, features, evaluation, live runner, frozen recipes (`frozen_recipe_*.json`), lab notebook |
| `tests/` | Feature causality and predictor round-trip tests |

Raw data, feature caches and trained models are not in the repository (they are large and rebuilt from the
public sources). `v4/README.md` lists every script; `v4/site_export.py` regenerates the site data.

```bash
pip install -r requirements.txt
python site/build.py          # rebuild docs/index.html from the exported data
```

### Replay any race

`v4/replay_race.py` downloads a race from OpenF1, forecasts every lap with a saved model (using the timing the
model was trained for) and writes one self-contained HTML page plus a parquet of the forecasts:

```bash
python v4/replay_race.py --year 2026 --event "Abu Dhabi"      # or --key 11436
python v4/replay_race.py --key 11436 --model v4/models/v11_live/next_lap --out v4/replays
```

The page says plainly whether the race was in the model's training data (then its errors are optimistic).
Models are not in the repository; `v4/train_live_v11.py` trains the production one from the public sources.

## Disclaimer

Unofficial fan project, not associated with Formula 1 or any of its companies. Timing data comes from OpenF1
and, for 2018–2022 and live use, from F1's timing feed through FastF1. Only derived lap-level numbers are
published here.
