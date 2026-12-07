"""Would existing (Task-A trained) models gain from Task-B timing at forecast time only?

Walk-forward CatBoost with the V10C config: trained on Task-A features of earlier races, applied to the
Task-B features of each dev race (lap just completed always known). Compare with dev_v5/v10c_cb_v10 (A->A)
and taskb_cb_v10 (B->B). Information for the live runner; no recipe or model changes.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import v5  # noqa: E402
import v10  # noqa: E402
import taskb  # noqa: E402

cfg = json.loads((HERE / "frozen_recipe_v10c.json").read_text(encoding="utf-8"))["config"]
oA, xA = v10.build_v10(L.ORIGINAL, "original"), v10.build_v10(L.EXTERNAL, "external2026")
oB, xB = taskb.build(L.ORIGINAL, "original"), taskb.build(L.EXTERNAL, "external2026")
A = v5.add_era_counter(pd.concat([oA, xA], ignore_index=True))
B = v5.add_era_counter(pd.concat([oB, xB], ignore_index=True))
A, B = A.loc[A.target_eligible], B.loc[B.target_eligible]
races = L.race_order(oA)[-29:] + L.race_order(xA)
t0 = time.perf_counter()
preds = []
for r in races:
    te = B.loc[B.session_key.eq(r)]
    tr = A.loc[A.session_date < te.session_date.min()]
    # walk_forward trains on rows of `elig` dated before the target race, so pass train + target rows
    p = L.walk_forward(pd.concat([tr, te]), [(r, te)], cfg, seeds=(17,))
    preds.append(p)
    print(r, f"{time.perf_counter() - t0:.0f}s", flush=True)
out = pd.concat(preds, ignore_index=True)
out.to_parquet(HERE / "dev_v5" / "taskb_infer_only_cb.parquet", index=False)
a = pd.read_parquet(HERE / "dev_v5" / "v10c_cb_v10.parquet")[["row_id", "prediction"]].rename(columns={"prediction": "AA"})
b = pd.read_parquet(HERE / "dev_v5" / "taskb_cb_v10.parquet")[["row_id", "prediction"]].rename(columns={"prediction": "BB"})
m = out.rename(columns={"prediction": "AB"}).merge(a, on="row_id").merge(b, on="row_id")
for c in ["AA", "AB", "BB"]:
    print(c, round((m.target_lap_time - m[c]).abs().mean(), 5))
print("rows", len(m))
