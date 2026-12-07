"""Adaptive intervals: conformal quantiles from earlier races, half-widths scaled by the
current race's live residual spread (laps published before the target's start)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inrace as R  # noqa: E402
import intervals as I  # noqa: E402
import v4lib as L  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "v4"
feat = L.build_v4(L.ORIGINAL, "original")
pred = pd.read_parquet(Path(__file__).parent / "dev" / f"{name}.parquet")
order = [r for r in L.race_order(feat) if r in set(pred.session_key)]
iv = I.sequential_intervals(pred, feat, order, n_bins=4, window_races=None)
st = R.live_stats(pred, feat, window=40, min_n=20)
iv = iv.merge(st[["row_id", "live_mad", "live_n"]], on="row_id", validate="one_to_one")
# calibration MAD per race from earlier races' residuals (same causal set as the quantiles)
resid = pred.assign(r=pred.target_lap_time - pred.prediction)
cal_mad = {}
for i, race in enumerate(order):
    prev = resid.loc[resid.session_key.isin(order[:i]), "r"]
    if len(prev):
        cal_mad[race] = float(np.median(np.abs(prev - prev.median())))
iv["cal_mad"] = iv.session_key.map(cal_mad)
print("static", json.dumps({k: {m: round(x, 3) for m, x in v.items()} for k, v in I.interval_report(iv).items()}))
for lo_clip, hi_clip in ((0.8, 2.0), (0.7, 3.0), (1.0, 3.0)):
    s = np.clip(iv.live_mad / iv.cal_mad, lo_clip, hi_clip).fillna(1.0)
    adj = iv.copy()
    for lvl in I.LEVELS:
        adj[f"lower{lvl}"] = adj.prediction - (adj.prediction - adj[f"lower{lvl}"]) * s
        adj[f"upper{lvl}"] = adj.prediction + (adj[f"upper{lvl}"] - adj.prediction) * s
    print(f"adaptive clip[{lo_clip},{hi_clip}]",
          json.dumps({k: {m: round(x, 3) for m, x in v.items()} for k, v in I.interval_report(adj).items()}))
