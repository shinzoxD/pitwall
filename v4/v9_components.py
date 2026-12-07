"""V9 non-CatBoost components on the 48-race dev walk-forward (library code = production code).
Usage: python v4/v9_components.py hgb|mlp [tag]
Features: frozen V8E3 config + race-control features (v9.RC_FEATURES)."""
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v9  # noqa: E402

HERE = Path(__file__).resolve().parent
KIND = sys.argv[1]
TAG = sys.argv[2] if len(sys.argv) > 2 else "v9"
OUT = HERE / "dev_v5" / f"{KIND}_{TAG}.parquet"
cfg = json.loads((HERE / "frozen_recipe_v8e3.json").read_text(encoding="utf-8"))["config"]
if TAG == "v9":
    cfg = {**cfg, "extra_numeric": cfg["extra_numeric"] + v9.RC_FEATURES}
elif TAG == "v9counts":  # count-type race-control features only
    cfg = {**cfg, "extra_numeric": cfg["extra_numeric"] + ["blue_n_120", "blue_n_race", "field_blue_60"]}
o, x = v9.build_v9(L.ORIGINAL, "original"), v9.build_v9(L.EXTERNAL, "external2026")
feat = pd.concat([o, x], ignore_index=True)
elig = feat.loc[feat.target_eligible].copy()
races = L.race_order(o)[-29:] + L.race_order(x)
preds, t0 = [], time.perf_counter()
for r in races:
    te = elig.loc[elig.session_key.eq(r)]
    if te.empty:
        continue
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
print(KIND, TAG, "MAE", round(L.metrics(out.target_lap_time, out.prediction)["mae"], 5), flush=True)
