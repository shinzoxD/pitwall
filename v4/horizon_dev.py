import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import horizon as Hz  # noqa: E402
import v4b  # noqa: E402
import v4lib as L  # noqa: E402

BASE = sys.argv[1] if len(sys.argv) > 1 else "median5"
OUT = Path(__file__).parent / "dev" / ("horizon_v4b.parquet" if BASE == "median5" else f"horizon_v4b_{BASE}.parquet")
cfg = {"v4_features": True, "driver_id": False, "extra_numeric": v4b.AHEAD_FEATURES, "iterations": 600,
       "base": BASE}
if not OUT.exists():
    feat = v4b.build_v4b(L.ORIGINAL, "original")
    rows = Hz.horizon_rows(feat, pd.read_parquet(L.ORIGINAL))
    print("horizon rows", len(rows), rows.groupby("h").size().to_dict(), flush=True)
    races = L.race_order(feat)[-29:]
    pred = Hz.walk_forward_h(rows, races, cfg, refit_every=3)
    pred.to_parquet(OUT, index=False)
pred = pd.read_parquet(OUT)
pred["last"] = pred.prior_clean_last
pred["damped_drift"] = pred.prior_clean_median_5 + 0.5 * np.clip(pred.prior_stint_slope, -.25, .25) * (pred.h + 1)
res = {}
for h, g in pred.groupby("h"):
    res[int(h)] = {m: round(float((g.target_h - g[m]).abs().mean()), 4) for m in ["prediction", "last", "damped_drift"]}
    res[int(h)]["n"] = len(g)
print(pd.DataFrame(res).T.to_string())
# cumulative 10-lap error on windows where all ten target laps exist
full = pred.groupby("row_id").h.transform("count").eq(10)
w = pred.loc[full].groupby("row_id").agg(y=("target_h", "sum"), p=("prediction", "sum"), l=("last", "sum"),
                                         s=("session_key", "first"))
print(json.dumps({"windows": len(w), "cum10_mae_model": round(float((w.y - w.p).abs().mean()), 4),
                  "cum10_mae_last": round(float((w.y - w.l).abs().mean()), 4),
                  "races": int(w.s.nunique())}))
