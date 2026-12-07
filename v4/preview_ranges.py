"""Range coverage on a previewed late-2026 race: production method (binned conformal calibrated on all
48 dev races' V9E3 walk-forward residuals + live blend 100/0.7), applied to the preview predictions."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import intervals as I  # noqa: E402
import v4b  # noqa: E402
import v4lib as L  # noqa: E402

key = int(sys.argv[1]) if len(sys.argv) > 1 else 11420
lp = HERE / "preview" / str(key) / "laps.parquet"
feat = pd.concat([v4b.build_v4b(L.ORIGINAL, "original"), v4b.build_v4b(L.EXTERNAL, "external2026"),
                  v4b.build_v4b(lp, f"preview_{key}_{hashlib.sha256(lp.read_bytes()).hexdigest()[:12]}")],
                 ignore_index=True)
cols = ["row_id", "session_key", "target_lap_time", "prediction"]
dev = pd.read_parquet(HERE / "dev_v5" / "v9e3_blend.parquet")[cols]
new = pd.read_parquet(HERE / "late2026_preview" / "frozen_recipe_v9e3" / f"{key}_predictions.parquet")[cols]
pred = pd.concat([dev, new], ignore_index=True)
order = [r for r in L.race_order(feat) if r in set(pred.session_key)]
assert order[-1] == key
iv = I.sequential_intervals(pred, feat, order, n_bins=4)
iv = iv.loc[iv.session_key.eq(key)].merge(feat[["row_id", "prediction_time", "label_available_at"]], on="row_id")
iv = iv.reset_index(drop=True)
iv["resid"] = iv.target_lap_time - iv.prediction
base = I.interval_report(iv)
W, N, WT = 100, 30, 0.7
for lvl, (qlo, qhi) in I.LEVELS.items():
    lo = (iv[f"lower{lvl}"] - iv.prediction).to_numpy().copy()
    hi = (iv[f"upper{lvl}"] - iv.prediction).to_numpy().copy()
    a = L._secs(iv.label_available_at)
    o = np.argsort(a, kind="stable")
    a, r = a[o], iv.resid.to_numpy()[o]
    n = np.searchsorted(a, L._secs(iv.prediction_time), side="right")
    for row in range(len(iv)):
        live = r[max(0, n[row] - W):n[row]]
        if len(live) >= N:
            lo[row] = (1 - WT) * lo[row] + WT * min(np.quantile(live, qlo), lo[row])
            hi[row] = (1 - WT) * hi[row] + WT * max(np.quantile(live, qhi), hi[row])
    iv[f"lower{lvl}"], iv[f"upper{lvl}"] = iv.prediction + lo, iv.prediction + hi
rep = I.interval_report(iv)
show = lambda d: {k: {m: round(v[m], 3) for m in ["coverage", "mean_width_s"]} for k, v in d.items()}  # noqa: E731
print("historical only:", json.dumps(show(base)))
print("production (with live blend):", json.dumps(show(rep)))
iv[["row_id", "lower80", "upper80", "lower90", "upper90"]].to_parquet(
    HERE / "late2026_preview" / "frozen_recipe_v9e3" / f"{key}_ranges.parquet", index=False)
