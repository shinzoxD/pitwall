"""How much does the lap-start cutoff cost? Compare anchors: protocol 'last clean lap' (prior_clean_last,
published at or before lap start) vs the immediately preceding lap when it is a clean target lap.
Also: how is prediction_time defined vs the previous lap's end (ms rounding)?"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v10  # noqa: E402

HERE = Path(__file__).resolve().parent
f = pd.concat([v10.build_v10(L.ORIGINAL, "original"), v10.build_v10(L.EXTERNAL, "external2026")], ignore_index=True)
f = f.loc[f.target_eligible].sort_values(["session_key", "driver_number", "lap_number"])
g = f.groupby(["session_key", "driver_number"])
f["prev_lap"] = g.lap_number.shift(1)
f["prev_target"] = g.target_lap_time.shift(1)
dev = set(pd.read_parquet(HERE / "dev_v5" / "v10c_cb_v10.parquet").session_key.astype(int))
f = f.loc[f.session_key.astype(int).isin(dev)]
cons = (f.lap_number - f.prev_lap == 1)
print("dev target rows", len(f), "previous lap also a clean target:", int(cons.sum()))
c = f.loc[cons]
stale = ~np.isclose(c.prior_clean_last, c.prev_target)
print("of those, protocol anchor is NOT the previous lap (published a few ms after lap start):",
      round(float(stale.mean()), 3))
for name, sub in (("all consecutive", c), ("stale subset", c.loc[stale]), ("fresh subset", c.loc[~stale])):
    print(f"{name:16s} n {len(sub):6d}  MAE protocol last {np.abs(sub.target_lap_time - sub.prior_clean_last).mean():.4f}"
          f"  MAE previous lap {np.abs(sub.target_lap_time - sub.prev_target).mean():.4f}")
cb = pd.read_parquet(HERE / "dev_v5" / "v10c_cb_v10.parquet")[["row_id", "prediction"]]
c2 = c.merge(cb, on="row_id")
st2 = ~np.isclose(c2.prior_clean_last, c2.prev_target)
print("V10C CatBoost MAE: stale rows", round(np.abs(c2.target_lap_time - c2.prediction)[st2].mean(), 4),
      " fresh rows", round(np.abs(c2.target_lap_time - c2.prediction)[~st2].mean(), 4))
# naive fix: V10C forecast shifted by (previous lap - protocol anchor) on stale rows (k fitted on 2024-25 only)
d = (c2.prev_target - c2.prior_clean_last).where(st2, 0)
is26 = c2.session_key > 11000
ks = np.linspace(0, 1, 21)
best = min(ks, key=lambda k: np.abs(c2.target_lap_time - c2.prediction - k * d)[~is26].mean())
e0 = np.abs(c2.target_lap_time - c2.prediction)
e1 = np.abs(c2.target_lap_time - c2.prediction - best * d)
print(f"shift by k*(prev - anchor), k={best:.2f} (fit 2024-25): 2026 consecutive rows {e0[is26].mean():.4f} -> {e1[is26].mean():.4f};"
      f" all {e0.mean():.4f} -> {e1.mean():.4f}")
