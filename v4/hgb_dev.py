"""Second model family for ensembling: sklearn HistGradientBoosting (absolute error) on V6 features.
Same 48-race walk-forward, CPU only. Writes dev_v5/hgb_v6.parquet and blend results vs V6."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v6  # noqa: E402

HERE = Path(__file__).resolve().parent
VARIANTS = {"": {}, "it1200": {"max_iter": 1200, "learning_rate": .03},
            "leaf64": {"max_leaf_nodes": 64, "min_samples_leaf": 20}}
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
FRESH = len(sys.argv) > 2 and sys.argv[2] == "fresh"
PARAMS = {"learning_rate": .05, "max_iter": 600, "max_leaf_nodes": 48, "min_samples_leaf": 40,
          "l2_regularization": 1.0, **VARIANTS[TAG]}
OUT = HERE / "dev_v5" / ((f"hgb_v6_{TAG}" if TAG else "hgb_v6") + ("_fresh" if FRESH else "") + ".parquet")
recipe = json.loads((HERE / "frozen_recipe_v6.json").read_text(encoding="utf-8"))
cfg = recipe["config"]
if FRESH:
    import v8
    cfg = {**cfg, "extra_numeric": cfg["extra_numeric"] + v8.V8_FEATURES}
    o, x = v8.build_v8(L.ORIGINAL, "original"), v8.build_v8(L.EXTERNAL, "external2026")
else:
    o, x = v6.build_v6(L.ORIGINAL, "original"), v6.build_v6(L.EXTERNAL, "external2026")
num, _ = L.feature_lists(cfg)
feat = pd.concat([o, x], ignore_index=True)
cats = ["circuit_short_name", "compound"]
for c in cats:
    feat[c] = feat[c].astype("category")
elig = feat.loc[feat.target_eligible].copy()
races = L.race_order(o)[-29:] + L.race_order(x)
cols = num + cats
if not OUT.exists():
    preds = []
    for r in races:
        te = elig.loc[elig.session_key.eq(r)]
        if te.empty:
            continue
        tr = elig.loc[elig.session_date < te.session_date.min()]
        t = time.perf_counter()
        m = HistGradientBoostingRegressor(loss="absolute_error", categorical_features="from_dtype",
                                          random_state=17, **PARAMS)
        m.fit(tr[cols], tr.target_lap_time.to_numpy(float) - L.base_values(tr, cfg))
        p = L.base_values(te, cfg) + m.predict(te[cols])
        preds.append(te[["row_id", "session_key", "target_lap_time"]].assign(prediction=p))
        pass
    pd.concat(preds, ignore_index=True).to_parquet(OUT, index=False)
h = pd.read_parquet(OUT).rename(columns={"prediction": "hgb"})
c = pd.read_parquet(HERE / "dev_v5" / "tel_it1400.parquet")[["row_id", "prediction"]].rename(columns={"prediction": "cb"})
d = h.merge(c, on="row_id")
is26 = d.session_key > 11000
for w in (0, .2, .3, .5, 1):
    p = (1 - w) * d.cb + w * d.hgb
    e = (d.target_lap_time - p).abs()
    print(f"w_hgb={w}: all {e.mean():.5f} orig {e[~is26].mean():.5f} 2026 {e[is26].mean():.5f}")
d["blend"] = 0.7 * d.cb + 0.3 * d.hgb
print("blend30 - cb bootstrap:", L.race_bootstrap(d, "blend", "cb"))
