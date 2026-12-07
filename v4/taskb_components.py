"""Task B (forecast at lap start + 1 s) components on the same 48-race dev walk-forward.

    python v4/taskb_components.py check            feature build + timing sanity checks only
    python v4/taskb_components.py cb|hgb|mlp v10|v9

Same configs as v10_components.py (frozen V9E3 config, + TEL10_FEATURES for v10). Output
dev_v5/taskb_<kind>_<tag>.parquet (+ reference columns for the cb run).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import v5  # noqa: E402
import v10  # noqa: E402
import taskb  # noqa: E402

KIND = sys.argv[1]
o, x = taskb.build(L.ORIGINAL, "original"), taskb.build(L.EXTERNAL, "external2026")
races = L.race_order(o)[-29:] + L.race_order(x)

if KIND == "check":
    f = pd.concat([o, x], ignore_index=True)
    f = f.loc[f.target_eligible & f.session_key.isin(races)].sort_values(["session_key", "driver_number", "lap_number"])
    g = f.groupby(["session_key", "driver_number"])
    prev_lap, prev_t = g.lap_number.shift(1), g.target_lap_time.shift(1)
    cons = f.lap_number - prev_lap == 1
    same = np.isclose(f.prior_clean_last[cons], prev_t[cons])
    print("dev eligible rows", len(f), "consecutive", int(cons.sum()), "anchor = previous lap:", round(float(same.mean()), 4))
    a = pd.read_parquet(HERE / "dev_v5" / "v10c_cb_v10.parquet")[["row_id"]]
    print("Task A dev rows", len(a), "common with Task B", int(f.row_id.isin(a.row_id).sum()))
    # no feature may use the current lap: lap number of the newest own lap in history < current lap
    print("laps_since_clean min", float(f.laps_since_clean.min()), "(must be >= 1)")
    com = f.loc[f.row_id.isin(a.row_id)]
    for name, fn in L.REFERENCES.items():
        print(f"  reference {name:14s} Task B {np.abs(com.target_lap_time - fn(com)).mean():.4f}")
    sys.exit()

TAG = sys.argv[2]
OUT = HERE / "dev_v5" / f"taskb_{KIND}_{TAG}.parquet"
cfg = json.loads((HERE / "frozen_recipe_v9e3.json").read_text(encoding="utf-8"))["config"]
if TAG == "v10":
    cfg = {**cfg, "extra_numeric": cfg["extra_numeric"] + v10.TEL10_FEATURES}
feat = v5.add_era_counter(pd.concat([o, x], ignore_index=True))
elig = feat.loc[feat.target_eligible].copy()
targets = [(r, elig.loc[elig.session_key.eq(r)]) for r in races if elig.session_key.eq(r).any()]
t0 = time.perf_counter()
if KIND == "cb":
    out = L.walk_forward(elig, targets, cfg, seeds=(17,))
    refs = pd.concat([te.assign(**{n: fn(te) for n, fn in L.REFERENCES.items()})[["row_id", *L.REFERENCES]]
                      for _, te in targets])
    out = out.merge(refs, on="row_id", how="left")
else:
    preds = []
    for r, te in targets:
        tr = elig.loc[elig.session_date < te.session_date.min()]
        if KIND == "hgb":
            m, num, cats = L.hgb_fit(tr, cfg, 17)
            p = L.base_values(te, cfg) + m.predict(L.hgb_frame(te, num, cats))
        else:
            p = L.MLPModel(cfg).fit(tr, 17).predict(te)
        preds.append(te[["row_id", "session_key", "target_lap_time"]].assign(prediction=p))
        print(r, f"{time.perf_counter() - t0:.0f}s", flush=True)
    out = pd.concat(preds, ignore_index=True)
out.to_parquet(OUT, index=False)
print(KIND, TAG, "Task B 48 MAE", round(L.metrics(out.target_lap_time, out.prediction)["mae"], 5),
      f"{time.perf_counter() - t0:.0f}s", flush=True)
