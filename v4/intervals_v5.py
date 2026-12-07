"""Interval calibration variants on the V4 sequence: 29 dev races + 19 2026 races (2026 = dev now)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inrace as R  # noqa: E402
import intervals as I  # noqa: E402
import v4b  # noqa: E402
import v4lib as L  # noqa: E402

HERE = Path(__file__).resolve().parent
orig = v4b.build_v4b(L.ORIGINAL, "original")
ext = v4b.build_v4b(L.EXTERNAL, "external2026")
feat = pd.concat([orig, ext], ignore_index=True)
dev = pd.read_parquet(HERE / "dev" / "v4b_base_last_it1400.parquet")[["row_id", "session_key", "target_lap_time", "prediction"]]
fin = pd.read_parquet(HERE / "final" / "predictions.parquet")[["row_id", "session_key", "target_lap_time", "v4_walkforward"]]
fin = fin.rename(columns={"v4_walkforward": "prediction"})
pred = pd.concat([dev, fin], ignore_index=True)
order = [r for r in L.race_order(orig) if r in set(dev.session_key)] + [r for r in L.race_order(ext) if r in set(fin.session_key)]
y26 = set(fin.session_key)
st = R.live_stats(pred, feat, window=40, min_n=20)
resid = pred.assign(r=pred.target_lap_time - pred.prediction)


def report(iv, label):
    a = I.interval_report(iv.loc[iv.session_key.isin(y26)])
    b = I.interval_report(iv.loc[~iv.session_key.isin(y26)])
    print(label, json.dumps({"2026": {k: {m: round(v[m], 3) for m in ["coverage", "mean_width_s", "worst_race_coverage"]}
                                      for k, v in a.items()},
                             "dev": {k: round(v["coverage"], 3) for k, v in b.items()}}))


for window in (None, 10, 6, 4):
    iv = I.sequential_intervals(pred, feat, order, n_bins=4, window_races=window)
    report(iv, f"static win={window}")
    iv = iv.merge(st[["row_id", "live_mad"]], on="row_id")
    cal = {}
    for i, race in enumerate(order):
        prev = order[:i] if window is None else order[max(0, i - window):i]
        r = resid.loc[resid.session_key.isin(prev), "r"]
        if len(r):
            cal[race] = float(np.median(np.abs(r - r.median())))
    s = np.clip(iv.live_mad / iv.session_key.map(cal), 0.8, 2.5).fillna(1.0)
    adj = iv.copy()
    for lvl in I.LEVELS:
        adj[f"lower{lvl}"] = adj.prediction - (adj.prediction - adj[f"lower{lvl}"]) * s
        adj[f"upper{lvl}"] = adj.prediction + (adj[f"upper{lvl}"] - adj.prediction) * s
    report(adj, f"adaptive win={window}")
