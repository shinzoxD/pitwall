"""Multi-lap stint model over the 48-race V5 development sequence (V4b vs V5 feature sets)."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import horizon as Hz  # noqa: E402
import v4b  # noqa: E402
import v4lib as L  # noqa: E402
import v5  # noqa: E402

HERE = Path(__file__).resolve().parent
if not (HERE / "final" / "receipt.json").exists():
    raise SystemExit("needs completed V4 2026 receipt")
import v6  # noqa: E402
import v8  # noqa: E402
o, x = v8.build_v8(L.ORIGINAL, "original"), v8.build_v8(L.EXTERNAL, "external2026")
rows = pd.concat([Hz.horizon_rows(o, pd.read_parquet(L.ORIGINAL)), Hz.horizon_rows(x, pd.read_parquet(L.EXTERNAL))],
                 ignore_index=True)
races = L.race_order(o)[-29:] + L.race_order(x)
y26 = set(x.session_key)
for name, cfg in {"v4b_last": {"v4_features": True, "driver_id": False, "extra_numeric": v4b.AHEAD_FEATURES,
                               "iterations": 600, "base": "last"},
                  "v5_last_l2_3": {"v4_features": True, "driver_id": False, "base": "last", "l2": 3.0,
                                   "extra_numeric": v4b.AHEAD_FEATURES + v5.TREND_FEATURES, "iterations": 600},
                  "v6_last": {"v4_features": True, "driver_id": False, "base": "last", "l2": 10.0, "iterations": 600,
                              "extra_numeric": v4b.AHEAD_FEATURES + v5.TREND_FEATURES + v6.TELEMETRY_FEATURES},
                  "v8_last": {"v4_features": True, "driver_id": False, "base": "last", "l2": 10.0, "iterations": 600,
                              "extra_numeric": v4b.AHEAD_FEATURES + v5.TREND_FEATURES + v6.TELEMETRY_FEATURES
                              + v8.V8_FEATURES}}.items():
    out = HERE / "dev_v5" / f"horizon_{name}.parquet"
    if not out.exists():
        Hz.walk_forward_h(rows, races, cfg, refit_every=3).to_parquet(out, index=False)
    p = pd.read_parquet(out)
    p["is26"] = p.session_key.isin(y26)
    summ = {}
    for h in (1, 5, 10):
        g = p.loc[p.h.eq(h)]
        summ[h] = {"all": round(float((g.target_h - g.prediction).abs().mean()), 4),
                   "2026": round(float((g.target_h - g.prediction).abs()[g.is26].mean()), 4),
                   "last_all": round(float((g.target_h - g.prior_clean_last).abs().mean()), 4)}
    full = p.groupby("row_id").h.transform("count").eq(10)
    w = p.loc[full].groupby("row_id").agg(y=("target_h", "sum"), p=("prediction", "sum"), l=("prior_clean_last", "sum"))
    summ["cum10"] = {"model": round(float((w.y - w.p).abs().mean()), 3), "last": round(float((w.y - w.l).abs().mean()), 3),
                     "windows": len(w)}
    print(name, json.dumps(summ), flush=True)
