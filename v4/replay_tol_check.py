"""Deterministic replay check of predictor cutoff_tol (0 vs 1 s) on one archived race.

The race is frozen every STEP seconds of race time (only data published by then, strategy_tool.freeze);
the production-style model forecasts every car's lap in progress with cutoff_tol 0 and 1. Each lap's
first forecast is kept; both settings are scored on the same laps.

    python v4/replay_tol_check.py 11420 v4/models/v9e3_prev_20261126_2050   (model not trained on 11420)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import predictor as P  # noqa: E402
import strategy as S  # noqa: E402
import strategy_tool as ST  # noqa: E402

key, model_dir = int(sys.argv[1]), Path(sys.argv[2])
STEP = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
raw = S.load_raw()
race = raw.loc[raw.session_key.eq(key)].drop(columns=["avail"]).copy()
start = pd.to_datetime(race.date_start, utc=True)
t0, t1 = start.min(), start.max()
model = P.V4Predictor.load(model_dir / "next_lap")
rows = {0.0: [], 1.0: []}
T = t0 + pd.Timedelta(seconds=STEP)
while T < t1:
    live, _ = ST.freeze(race, (T - t0) / (t1 - t0))
    if live.lap_duration.isna().any():
        for tol in rows:
            try:
                fc = model.predict(live, race_control=None, cutoff_tol=tol)  # archived messages, cut at lap start
                rows[tol].append(fc.assign(made_at=T))
            except ValueError:
                pass
    T += pd.Timedelta(seconds=STEP)
act = race.assign(row_id=race.session_key.astype(str) + ":" + race.driver_number.astype(str) + ":"
                  + race.lap_number.astype(str)).set_index("row_id")
res = {}
for tol, parts in rows.items():
    h = pd.concat(parts).sort_values("made_at").drop_duplicates("row_id", keep="first")
    h["actual"] = h.row_id.map(act.lap_duration)
    h["clean"] = h.row_id.map(act.is_clean_target.astype("boolean"))
    res[tol] = h.loc[h.clean.fillna(False) & h.actual.notna()].set_index("row_id")
common = res[0.0].index.intersection(res[1.0].index)
if len(sys.argv) > 4:  # save the forecasts (both settings) for other comparisons
    pd.concat([h.assign(cutoff_tol=t) for t, h in res.items()]).reset_index().to_parquet(sys.argv[4], index=False)
for tol, h in res.items():
    h = h.loc[common]
    e = (h.actual - h.prediction).abs()
    print(f"cutoff_tol {tol:.0f}: {len(h)} clean laps, MAE {e.mean():.4f}, 80% hit "
          f"{((h.actual >= h.lower80) & (h.actual <= h.upper80)).mean():.3f}, mean 80% width {(h.upper80 - h.lower80).mean():.2f}")
