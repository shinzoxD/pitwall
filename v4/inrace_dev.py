import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inrace as R  # noqa: E402
import v4lib as L  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "v4"
feat = L.build_v4(L.ORIGINAL, "original")
pred = pd.read_parquet(Path(__file__).parent / "dev" / f"{name}.parquet")
base = L.metrics(pred.target_lap_time, pred.prediction)["mae"]
print("base", round(base, 5))
rows = []
for same in (False, True):
    for window in ((20, 40, 80) if not same else (5, 10, 20)):
        st = R.live_stats(pred, feat, window=window, min_n=5 if same else 10, same_driver=same)
        for lam in (0.25, 0.5, 0.75, 1.0):
            adj = st.prediction + lam * st.live_median.fillna(0.0)
            m = L.metrics(st.target_lap_time, adj)
            rows.append({"same_driver": same, "window": window, "lam": lam, "mae": m["mae"],
                         "median_ae": m["median_ae"], "gain": base - m["mae"]})
print(pd.DataFrame(rows).sort_values("mae").round(5).to_string(index=False))
