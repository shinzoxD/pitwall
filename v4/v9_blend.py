"""V9E3 vs V8E3 on the 48-race dev walk-forward, same fixed weights (.375 CatBoost / .375 HGB / .25 MLP)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402

D = Path(__file__).resolve().parent / "dev_v5"


def col(name, f):
    return pd.read_parquet(D / f)[["row_id", "prediction"]].rename(columns={"prediction": name})


d = pd.read_parquet(D / "mlp_v8.parquet").rename(columns={"prediction": "mlp8"})
for name, f in [("cb8", "fresh_it1400.parquet"), ("cb9", "rc_it1400.parquet"), ("hgb8", "hgb_v8.parquet"),
                ("hgb9", "hgb_v9.parquet"), ("mlp9", "mlp_v9.parquet")]:
    d = d.merge(col(name, f), on="row_id")
d["v8e3"] = .375 * d.cb8 + .375 * d.hgb8 + .25 * d.mlp8
d["v9e3"] = .375 * d.cb9 + .375 * d.hgb9 + .25 * d.mlp8
d["v9e3_mlp9"] = .375 * d.cb9 + .375 * d.hgb9 + .25 * d.mlp9
d["v9_hgbonly"] = .375 * d.cb8 + .375 * d.hgb9 + .25 * d.mlp8
sig = pd.read_parquet(D / "err_signals.parquet")
d = d.merge(sig, on="row_id", how="left")
is26 = d.session_key > 11000
for c in ["cb8", "cb9", "hgb8", "hgb9", "mlp8", "mlp9", "v8e3", "v9e3", "v9e3_mlp9", "v9_hgbonly"]:
    e = (d.target_lap_time - d[c]).abs()
    print(f"{c:11s} all {e.mean():.5f} orig {e[~is26].mean():.5f} 2026 {e[is26].mean():.5f} median {e.median():.4f}")
print("v9e3 - v8e3 bootstrap all:", L.race_bootstrap(d, "v9e3", "v8e3"))
print("v9e3 - v8e3 bootstrap 2026:", L.race_bootstrap(d.loc[is26], "v9e3", "v8e3"))
print("v9e3 - v8e3 bootstrap orig:", L.race_bootstrap(d.loc[~is26], "v9e3", "v8e3"))
g = d.assign(a=(d.target_lap_time - d.v9e3).abs(), b=(d.target_lap_time - d.v8e3).abs()).groupby("session_key")[["a", "b"]].mean()
print("races where V9E3 better:", int((g.a < g.b).sum()), "of", len(g))
for name, m in [("blue flag in last 120 s", d.blue_recent > 0), ("0-30 s after caution", d.since_neut <= 30),
                ("other rows", (d.blue_recent == 0) & ~(d.since_neut <= 30))]:
    s = d.loc[m]
    print(f"{name:25s} n={len(s):6d} v8e3 {(s.target_lap_time - s.v8e3).abs().mean():.4f} "
          f"v9e3 {(s.target_lap_time - s.v9e3).abs().mean():.4f}")
d[["row_id", "session_key", "target_lap_time", "v9e3"]].rename(columns={"v9e3": "prediction"}).to_parquet(
    D / "v9e3_blend.parquet", index=False)
