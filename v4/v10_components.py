"""V10 components on the dev walk-forward (library code = production code).

    python v4/v10_components.py cb|hgb|mlp v10|v9 [--lv]

Config: frozen V9E3 config, + v10.TEL10_FEATURES for tag v10 (tag v9 = control).
Default: the same 48 dev races as V9 (compare with dev_v5/rc_it1400.parquet, hgb_v9.parquet,
mlp_v8.parquet). --lv: Las Vegas 2026 (preview data) only, trained on all 90 earlier races.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import v5  # noqa: E402
import v6  # noqa: E402
import v10  # noqa: E402

KIND, TAG, LV = sys.argv[1], sys.argv[2], "--lv" in sys.argv
OUT = HERE / "dev_v5" / f"v10c_{KIND}_{TAG}{'_lv' if LV else ''}.parquet"
recipe = json.loads((HERE / "frozen_recipe_v9e3.json").read_text(encoding="utf-8"))
cfg = recipe["config"]
if TAG == "v10":
    cfg = {**cfg, "extra_numeric": cfg["extra_numeric"] + v10.TEL10_FEATURES,
           "mlp_drop": cfg.get("mlp_drop", []) + ([] if KIND == "mlp" else [])}
o, x = v10.build_v10(L.ORIGINAL, "original"), v10.build_v10(L.EXTERNAL, "external2026")
parts = [o, x]
if LV:
    v6.RAW_DIRS.append(HERE / "preview/11420/raw")
    lp = HERE / "preview/11420/laps.parquet"
    parts.append(v10.build_v10(lp, f"preview_11420_{hashlib.sha256(lp.read_bytes()).hexdigest()[:12]}"))
feat = v5.add_era_counter(pd.concat(parts, ignore_index=True))
elig = feat.loc[feat.target_eligible].copy()
races = [11420] if LV else L.race_order(o)[-29:] + L.race_order(x)
targets = [(r, elig.loc[elig.session_key.eq(r)]) for r in races if elig.session_key.eq(r).any()]
t0 = time.perf_counter()
if KIND == "cb":
    out = L.walk_forward(elig, targets, cfg, seeds=(17,))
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
print(KIND, TAG, "LV" if LV else "48", "MAE", round(L.metrics(out.target_lap_time, out.prediction)["mae"], 5),
      f"{time.perf_counter() - t0:.0f}s", flush=True)
