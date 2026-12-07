"""Blend historical binned conformal quantiles with the current race's live residual quantiles."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intervals as I  # noqa: E402
import v4b  # noqa: E402
import v4lib as L  # noqa: E402

HERE = Path(__file__).resolve().parent
orig = v4b.build_v4b(L.ORIGINAL, "original")
ext = v4b.build_v4b(L.EXTERNAL, "external2026")
feat = pd.concat([orig, ext], ignore_index=True)
dev = pd.read_parquet(HERE / "dev" / "v4b_base_last_it1400.parquet")[["row_id", "session_key", "target_lap_time", "prediction"]]
fin = pd.read_parquet(HERE / "final" / "predictions.parquet")[["row_id", "session_key", "target_lap_time", "v4_walkforward"]]
pred = pd.concat([dev, fin.rename(columns={"v4_walkforward": "prediction"})], ignore_index=True)
order = [r for r in L.race_order(orig) if r in set(dev.session_key)] + [r for r in L.race_order(ext) if r in set(fin.session_key)]
y26 = set(fin.session_key)
iv = I.sequential_intervals(pred, feat, order, n_bins=4, window_races=None)
iv = iv.merge(feat[["row_id", "prediction_time", "label_available_at", "driver_number"]], on="row_id")
iv["resid"] = iv.target_lap_time - iv.prediction


def live_quantiles(df, window, min_n, qs):
    out = {q: np.full(len(df), np.nan) for q in qs}
    df = df.reset_index(drop=True)
    for _, idx in df.groupby("session_key").indices.items():
        s = df.iloc[idx]
        a = L._secs(s.label_available_at)
        o = np.argsort(a, kind="stable")
        a, r = a[o], s.resid.to_numpy()[o]
        hi = np.searchsorted(a, L._secs(s.prediction_time), side="right")
        for k, row in enumerate(idx):
            sel = r[max(0, hi[k] - window):hi[k]]
            if len(sel) >= min_n:
                for q in qs:
                    out[q][row] = np.quantile(sel, q)
    return df, out


for window, w_hist in ((60, .5), (100, .5), (100, .3), (150, .5)):
    df, lq = live_quantiles(iv, window, 30, [.05, .1, .9, .95])
    adj = df.copy()
    for lvl, (lo, hi) in I.LEVELS.items():
        hist_lo, hist_hi = adj[f"lower{lvl}"] - adj.prediction, adj[f"upper{lvl}"] - adj.prediction
        live_lo, live_hi = pd.Series(lq[lo]), pd.Series(lq[hi])
        new_lo = np.where(live_lo.notna(), w_hist * hist_lo + (1 - w_hist) * np.minimum(live_lo, hist_lo), hist_lo)
        new_hi = np.where(live_hi.notna(), w_hist * hist_hi + (1 - w_hist) * np.maximum(live_hi, hist_hi), hist_hi)
        adj[f"lower{lvl}"], adj[f"upper{lvl}"] = adj.prediction + new_lo, adj.prediction + new_hi
    a = I.interval_report(adj.loc[adj.session_key.isin(y26)])
    b = I.interval_report(adj.loc[~adj.session_key.isin(y26)])
    print(f"window={window} w_hist={w_hist}", json.dumps({"2026": {k: {m: round(v[m], 3) for m in ["coverage", "mean_width_s", "worst_race_coverage"]} for k, v in a.items()},
                                                        "dev": {k: (round(v["coverage"], 3), round(v["mean_width_s"], 3)) for k, v in b.items()}}))
