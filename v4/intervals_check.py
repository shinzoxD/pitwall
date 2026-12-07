"""Coverage of the production range method (binned conformal + live blend 100/0.7) on a 48-race dev file."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intervals as I  # noqa: E402
import v4b  # noqa: E402
import v4lib as L  # noqa: E402

name = sys.argv[1]
HERE = Path(__file__).resolve().parent
orig, ext = v4b.build_v4b(L.ORIGINAL, "original"), v4b.build_v4b(L.EXTERNAL, "external2026")
feat = pd.concat([orig, ext], ignore_index=True)
pred = pd.read_parquet(HERE / "dev_v5" / f"{name}.parquet")[["row_id", "session_key", "target_lap_time", "prediction"]]
order = [r for r in L.race_order(feat) if r in set(pred.session_key)]
iv = I.sequential_intervals(pred, feat, order, n_bins=4)
iv = iv.merge(feat[["row_id", "prediction_time", "label_available_at"]], on="row_id").reset_index(drop=True)
iv["resid"] = iv.target_lap_time - iv.prediction
W, N, WT = 100, 30, 0.7
for lvl, (qlo, qhi) in I.LEVELS.items():
    lo = (iv[f"lower{lvl}"] - iv.prediction).to_numpy().copy()
    hi = (iv[f"upper{lvl}"] - iv.prediction).to_numpy().copy()
    for _, idx in iv.groupby("session_key").indices.items():
        s = iv.iloc[idx]
        a = L._secs(s.label_available_at)
        o = np.argsort(a, kind="stable")
        a, r = a[o], s.resid.to_numpy()[o]
        n = np.searchsorted(a, L._secs(s.prediction_time), side="right")
        for k, row in enumerate(idx):
            live = r[max(0, n[k] - W):n[k]]
            if len(live) >= N:
                lo[row] = (1 - WT) * lo[row] + WT * min(np.quantile(live, qlo), lo[row])
                hi[row] = (1 - WT) * hi[row] + WT * max(np.quantile(live, qhi), hi[row])
    iv[f"lower{lvl}"], iv[f"upper{lvl}"] = iv.prediction + lo, iv.prediction + hi
is26 = iv.session_key > 11000
for tag, part in (("2026", iv.loc[is26]), ("2024-25", iv.loc[~is26])):
    rep = I.interval_report(part)
    print(tag, json.dumps({k: {m: round(v[m], 3) for m in ["coverage", "mean_width_s", "worst_race_coverage"]}
                           for k, v in rep.items()}))
