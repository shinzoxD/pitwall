import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intervals as I  # noqa: E402
import v4lib as L  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "v4"
feat = L.build_v4(L.ORIGINAL, "original")
pred = pd.read_parquet(Path(__file__).parent / "dev" / f"{name}.parquet")
order = [r for r in L.race_order(feat) if r in set(pred.session_key)]
res = {}
for bins in (1, 4, 8):
    for window in (None, 10):
        iv = I.sequential_intervals(pred, feat, order, n_bins=bins, window_races=window)
        res[f"bins{bins}_win{window}"] = {"races": int(iv.session_key.nunique()), "n": len(iv),
                                          **I.interval_report(iv)}
for k, v in res.items():
    print(k, json.dumps({lvl: {m: round(x, 3) for m, x in v[lvl].items()} for lvl in I.LEVELS}), v["n"])
