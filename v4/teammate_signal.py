"""Is there team-mate signal left in V8E3 dev errors?  Team-mate's latest published clean-lap
residual (lap - its prior median5) vs the whole field's, both known before our lap start."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_drivers as FD  # noqa: E402
import v4lib as L  # noqa: E402
import v8  # noqa: E402

HERE = Path(__file__).resolve().parent
p = pd.read_parquet(HERE / "dev_v5" / "v8e3_blend.parquet")[["row_id", "prediction"]]
feat = pd.concat([v8.build_v8(L.ORIGINAL, "original"), v8.build_v8(L.EXTERNAL, "external2026")], ignore_index=True)
tm = FD.team_map(feat.session_key.unique(), fetch_missing=False)
tm["driver_number"] = tm.driver_number.astype(str)
feat["driver_number"] = feat.driver_number.astype(str)
tm["session_key"] = tm.session_key.astype(feat.session_key.dtype)
feat = feat.merge(tm, on=["session_key", "driver_number"], how="left")
elig = feat.loc[feat.target_eligible].copy()
elig["resid"] = elig.target_lap_time - elig.prior_clean_median_5
elig["avail"] = L._secs(elig.label_available_at)
d = p.merge(feat, on="row_id")
d["cut"] = L._secs(d.prediction_time)
d["tm_resid"] = np.nan
d["tm_age"] = np.nan
for (sk, team), g in d.groupby(["session_key", "team_name"]):
    src = elig.loc[elig.session_key.eq(sk) & elig.team_name.eq(team)]
    for drv, gi in g.groupby("driver_number"):
        mate = src.loc[src.driver_number.ne(drv)].sort_values("avail")
        if mate.empty:
            continue
        a = mate.avail.to_numpy()
        k = np.searchsorted(a, gi.cut.to_numpy(), side="right")
        ok = k > 0
        r = mate.resid.to_numpy()
        d.loc[gi.index[ok], "tm_resid"] = r[k[ok] - 1]
        d.loc[gi.index[ok], "tm_age"] = gi.cut.to_numpy()[ok] - a[k[ok] - 1]
d["err"] = d.target_lap_time - d.prediction
s = d.loc[d.tm_resid.notna() & d.field_resid_w1.notna() & (d.tm_age < 200)]
print("rows", len(s), "of", len(d))
print("corr(err, tm_resid)", round(s.err.corr(s.tm_resid), 4))
print("corr(err, field_resid_w1)", round(s.err.corr(s.field_resid_w1), 4))
print("corr(err, tm_resid - field_resid_w1)", round(s.err.corr(s.tm_resid - s.field_resid_w1), 4))
print("spearman(err, tm - field)", round(s.err.corr(s.tm_resid - s.field_resid_w1, method="spearman"), 4))
# simple shrink test: err ~ b * clip(tm - field); fit b on orig, apply on 2026 and vice versa
x = (s.tm_resid - s.field_resid_w1).clip(-2, 2)
for b in (0, .05, .1, .15, .2):
    adj = (s.err - b * x).abs()
    print(f"b={b}: MAE {adj.mean():.5f} orig {adj[s.session_key < 11000].mean():.5f} 2026 {adj[s.session_key > 11000].mean():.5f}")
