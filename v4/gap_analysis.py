"""Where is the remaining error? V10C CatBoost dev predictions vs the hindsight (noise-floor) model.

Prints total excess abs error (causal - hindsight) by bucket, so the biggest reducible pockets show up.
Information only; no model is changed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v10  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE / "dev_v5"
nf = pd.read_parquet(D / "noise_floor.parquet")
print("noise_floor cols:", list(nf.columns)[:40])
cb = pd.read_parquet(D / "v10c_cb_v10.parquet")[["row_id", "prediction"]].rename(columns={"prediction": "cb10"})
feat = pd.concat([v10.build_v10(L.ORIGINAL, "original"), v10.build_v10(L.EXTERNAL, "external2026")], ignore_index=True)
print("feature cols:", len(feat.columns))
print(sorted(feat.columns))
hcol = [c for c in nf.columns if "hind" in c.lower()]
print("hindsight cols:", hcol)
d = cb.merge(feat, on="row_id")
if hcol:
    d = d.merge(nf[["row_id", hcol[0]]].rename(columns={hcol[0]: "hind"}), on="row_id", how="left")
d["ae"] = (d.target_lap_time - d.cb10).abs()
d["err"] = d.target_lap_time - d.cb10
d["ae_h"] = (d.target_lap_time - d.hind).abs() if "hind" in d else np.nan
d["excess"] = d.ae - d.ae_h
print("\nrows", len(d), "MAE", round(d.ae.mean(), 4), "hindsight", round(d.ae_h.mean(), 4))
tot = d.excess.sum()


def table(name, key):
    g = d.assign(k=key).groupby("k", observed=True).agg(n=("ae", "size"), mae=("ae", "mean"), bias=("err", "mean"),
                                                         mae_h=("ae_h", "mean"), excess=("excess", "sum"))
    g["share_excess"] = g.excess / tot
    g["share_rows"] = g.n / len(d)
    print(f"\n== {name}\n", g.round(3).to_string())


table("year", np.where(d.session_key > 11000, "2026", "2024-25"))
table("stint_lap", pd.cut(d.stint_lap, [-1, 1, 2, 3, 5, 8, 15, 25, 80]))
table("since_caution_end", pd.cut(d.since_caution_end, [-1, 30, 60, 120, 300, 1e9]))
table("ahead_gap", pd.cut(d.ahead_gap_s, [-1, .7, 1.2, 2, 4, 1e9]))
table("laps_down", d.laps_down.clip(upper=2))
table("lap_number", pd.cut(d.lap_number, [0, 5, 10, 20, 40, 60, 90]))
for c in ["humidity", "track_temperature", "air_temperature", "rainfall"]:
    if c in d:
        table(c, pd.qcut(d[c], 5, duplicates="drop"))
per = d.groupby(["session_key", "circuit_short_name"]).agg(n=("ae", "size"), mae=("ae", "mean"), mae_h=("ae_h", "mean"),
                                                            excess=("excess", "sum"), bias=("err", "mean"))
per["share_excess"] = per.excess / tot
print("\n== worst races by excess\n", per.sort_values("excess", ascending=False).head(12).round(3).to_string())
print("\n== best races\n", per.sort_values("mae").head(5).round(3).to_string())
# within-race: errors autocorrelated per driver? (would mean a per-driver online bias term could help)
d = d.sort_values(["session_key", "driver_number", "lap_number"])
d["prev_err"] = d.groupby(["session_key", "driver_number"]).err.shift(1)
d["prev_err2"] = d.groupby(["session_key", "driver_number"]).err.shift(2)
print("\ncorr(err, prev err same driver):", round(d[["err", "prev_err"]].corr().iloc[0, 1], 3),
      " lag2:", round(d[["err", "prev_err2"]].corr().iloc[0, 1], 3))
# NOTE prev_err is the previous TARGET lap; it is causally available only if that lap ended before lap start
# (it always has, for consecutive clean laps), so a residual-memory feature is legitimate.
d["sign_prev"] = np.sign(d.prev_err)
print(d.groupby("sign_prev").err.agg(["size", "mean", "median"]).round(3))
d[["row_id", "err", "prev_err"]].to_parquet(D / "gap_analysis_rows.parquet", index=False)
