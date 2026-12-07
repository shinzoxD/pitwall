"""MLP with fresh features, seeds 42 and 73 (seed 17 already saved), then 3-seed average in V8E3."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v8  # noqa: E402

HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE / "frozen_recipe_v8e3.json").read_text(encoding="utf-8"))["config"]
o, x = v8.build_v8(L.ORIGINAL, "original"), v8.build_v8(L.EXTERNAL, "external2026")
elig = pd.concat([o, x], ignore_index=True).loc[lambda f: f.target_eligible]
races = L.race_order(o)[-29:] + L.race_order(x)
for seed in (42, 73):
    out = HERE / "dev_v5" / f"mlp_v8_seed{seed}.parquet"
    if out.exists():
        continue
    preds = []
    for r in races:
        te = elig.loc[elig.session_key.eq(r)]
        if te.empty:
            continue
        tr = elig.loc[elig.session_date < te.session_date.min()]
        preds.append(te[["row_id"]].assign(prediction=L.MLPModel(cfg).fit(tr, seed).predict(te)))
    pd.concat(preds).to_parquet(out, index=False)
    print("seed", seed, "done", flush=True)
d = HERE / "dev_v5"
c = pd.read_parquet(d / "v8e3_blend.parquet")
m17 = pd.read_parquet(d / "mlp_v6_fresh.parquet")[["row_id", "prediction"]].rename(columns={"prediction": "m17"})
c = c.merge(m17, on="row_id")
for s in (42, 73):
    c = c.merge(pd.read_parquet(d / f"mlp_v8_seed{s}.parquet").rename(columns={"prediction": f"m{s}"}), on="row_id")
c["m3"] = c[["m17", "m42", "m73"]].mean(axis=1)
c["v8e3_m3"] = c.prediction - .25 * c.m17 + .25 * c.m3
is26 = c.session_key > 11000
for col in ["m17", "m3", "prediction", "v8e3_m3"]:
    e = (c.target_lap_time - c[col]).abs()
    print(f"{col}: all {e.mean():.5f} orig {e[~is26].mean():.5f} 2026 {e[is26].mean():.5f}")
