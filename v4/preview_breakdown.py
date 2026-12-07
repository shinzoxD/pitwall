"""Breakdown of the unofficial Las Vegas preview (v4/late2026_preview)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
key = int(sys.argv[1]) if len(sys.argv) > 1 else 11420
P = HERE / "late2026_preview"
d = pd.read_parquet(P / "frozen_recipe_v9e3" / f"{key}_predictions.parquet").rename(columns={"prediction": "v9e3"})
for tag, col in [("frozen_recipe_v8e3", "v8e3"), ("frozen_recipe", "v4")]:
    f = P / tag / f"{key}_predictions.parquet"
    if f.exists():
        d = d.merge(pd.read_parquet(f)[["row_id", "prediction"]].rename(columns={"prediction": col}), on="row_id")
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import v9  # noqa: E402
import v6  # noqa: E402
v6.RAW_DIRS.append(HERE / "preview" / str(key) / "raw")
import hashlib  # noqa: E402
lp = HERE / "preview" / str(key) / "laps.parquet"
feat = v9.build_v9(lp, f"preview_{key}_{hashlib.sha256(lp.read_bytes()).hexdigest()[:12]}")
d = d.merge(feat[["row_id", "stint_lap", "compound", "since_caution_end", "lap_number"]] if "compound" in feat
            else feat[["row_id", "stint_lap", "since_caution_end"]], on="row_id", how="left")
models = [c for c in ["v9e3", "v8e3", "v4", "last_clean", "damped_drift"] if c in d]
err = {m: (d.target_lap_time - d[m]).abs() for m in models}
print("laps", len(d), "drivers", d.driver_number.nunique())
print("MAE", {m: round(e.mean(), 4) for m, e in err.items()})
print("median abs err", {m: round(e.median(), 4) for m, e in err.items()})
print("bias (actual - pred) v9e3: %.3f" % (d.target_lap_time - d.v9e3).mean())


def grp(name, key_series):
    g = pd.DataFrame({"g": key_series, **{m: err[m] for m in ["v9e3", "last_clean"]},
                      "bias": d.target_lap_time - d.v9e3}).groupby("g", observed=True)
    out = g.agg(n=("v9e3", "size"), v9e3=("v9e3", "mean"), last_clean=("last_clean", "mean"), bias=("bias", "mean"))
    print(f"\n-- by {name}\n", out.round(3).to_string())


grp("stint lap", pd.cut(d.stint_lap, [-1, 2, 5, 10, 20, 100]))
grp("time since caution end (s)", pd.cut(d.since_caution_end.fillna(1e9), [-1, 30, 120, 600, 1e10]))
grp("race third", pd.qcut(d.lap_number, 3) if "lap_number" in d else pd.Series(0, index=d.index))
per = pd.DataFrame({"drv": d.driver_number, "e": err["v9e3"], "b": d.target_lap_time - d.v9e3}).groupby("drv").agg(
    n=("e", "size"), mae=("e", "mean"), bias=("b", "mean")).sort_values("mae")
print("\n-- per driver (worst 5)\n", per.tail(5).round(3).to_string())
print("\nshare of laps where v9e3 beats last_clean: %.3f" % (err["v9e3"] < err["last_clean"]).mean())
print("errors > 1.5 s: v9e3 %d, last_clean %d" % ((err["v9e3"] > 1.5).sum(), (err["last_clean"] > 1.5).sum()))
