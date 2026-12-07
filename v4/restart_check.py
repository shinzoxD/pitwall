"""Do restart laps (lap start shortly after a caution period ends) show a consistent bias in development?"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import v9  # noqa: E402

d = pd.read_parquet(HERE / "dev_v5" / "v9e3_blend.parquet").rename(columns={"prediction": "v9e3"})
f = pd.concat([v9.build_v9(L.ORIGINAL, "original"), v9.build_v9(L.EXTERNAL, "external2026")], ignore_index=True)
cols = ["row_id", "since_caution_end", "stint_lap", "lap_number", "prior_clean_last"]
cols = [c for c in cols if c in f]
d = d.merge(f[cols], on="row_id", how="left")
d["err"] = (d.target_lap_time - d.v9e3).abs()
d["bias"] = d.target_lap_time - d.v9e3
d["lc_err"] = (d.target_lap_time - d.prior_clean_last).abs() if "prior_clean_last" in d else float("nan")
d["bin"] = pd.cut(d.since_caution_end.fillna(1e9), [-1, 15, 30, 60, 120, 600, 1e10])
d["y26"] = d.session_key > 11000
print(d.groupby(["y26", "bin"], observed=True).agg(n=("err", "size"), mae=("err", "mean"), bias=("bias", "mean"),
                                                   lc=("lc_err", "mean")).round(3).to_string())
r = d.loc[d.since_caution_end <= 30]
print("\nrestart laps per race (<=30 s): races with any", r.session_key.nunique(), "of", d.session_key.nunique())
print(r.groupby("session_key").agg(n=("err", "size"), bias=("bias", "mean")).describe().round(3).to_string())
print("\nshare of restart laps with positive bias: %.3f" % (r.bias > 0).mean())

circ = f[["row_id", "circuit_short_name", "track_temperature"]] if "track_temperature" in f else f[["row_id", "circuit_short_name"]]
r = r.merge(circ, on="row_id", how="left")
print(r.groupby("circuit_short_name").agg(n=("err", "size"), mae=("err", "mean"), bias=("bias", "mean")).round(3).sort_values("bias").to_string())
if "track_temperature" in r:
    print(r.groupby(pd.qcut(r.track_temperature, 4), observed=True).agg(n=("err", "size"), bias=("bias", "mean")).round(3).to_string())
