"""V10E3 vs V9E3 on the 48 dev races (+ Las Vegas check). Same blend weights, paired whole-race bootstrap.

Decision rule (as for every earlier version): adopt only if the all-race 95% interval of
MAE(V10E3) - MAE(V9E3) is below zero and 2026 is not worse (point estimate <= 0).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent / "dev_v5"


def col(name, f):
    return pd.read_parquet(D / f)[["row_id", "prediction"]].rename(columns={"prediction": name})


d = pd.read_parquet(D / "mlp_v8.parquet")[["row_id", "session_key", "target_lap_time", "prediction"]].rename(
    columns={"prediction": "mlp8"})
for name, f in [("cb9", "rc_it1400.parquet"), ("hgb9", "hgb_v9.parquet"), ("cb10", "v10c_cb_v10.parquet"),
                ("hgb10", "v10c_hgb_v10.parquet"), ("mlp10", "v10c_mlp_v10.parquet")]:
    if (D / f).exists():
        d = d.merge(col(name, f), on="row_id")
d["v9e3"] = .375 * d.cb9 + .375 * d.hgb9 + .25 * d.mlp8
if {"cb10", "hgb10"} <= set(d.columns):
    d["v10e3"] = .375 * d.cb10 + .375 * d.hgb10 + .25 * d.mlp8
if "mlp10" in d and "v10e3" in d:
    d["v10e3_mlp10"] = .375 * d.cb10 + .375 * d.hgb10 + .25 * d.mlp10
is26 = d.session_key > 11000
cols = [c for c in ["cb9", "cb10", "hgb9", "hgb10", "mlp8", "mlp10", "v9e3", "v10e3", "v10e3_mlp10"] if c in d]
for c in cols:
    e = (d.target_lap_time - d[c]).abs()
    print(f"{c:12s} all {e.mean():.5f}  2024-25 {e[~is26].mean():.5f}  2026 {e[is26].mean():.5f}")


def boot(a, b, mask, n=10000, seed=0):
    sub = d.loc[mask]
    g = pd.DataFrame({"r": sub.session_key, "ea": (sub.target_lap_time - sub[a]).abs(),
                      "eb": (sub.target_lap_time - sub[b]).abs()}).groupby("r").agg(sa=("ea", "sum"), sb=("eb", "sum"),
                                                                                   n=("ea", "size"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n, len(g)))
    sa, sb, nn = g.sa.to_numpy()[idx].sum(1), g.sb.to_numpy()[idx].sum(1), g.n.to_numpy()[idx].sum(1)
    diff = (sa - sb) / nn
    better = int(((g.sa / g.n) < (g.sb / g.n)).sum())
    return float((g.sa.sum() - g.sb.sum()) / g.n.sum()), np.percentile(diff, [2.5, 97.5]).round(4).tolist(), better, len(g)


res = {}
for cand in [c for c in ["v10e3", "v10e3_mlp10"] if c in d]:
    res[cand] = {}
    for tag, m in (("all", np.ones(len(d), bool)), ("2026", is26.to_numpy()), ("2024-25", (~is26).to_numpy())):
        point, ci, better, races = boot(cand, "v9e3", m)
        res[cand][tag] = {"diff": round(point, 5), "ci95": ci, "better_races": f"{better}/{races}"}
    print(cand, json.dumps(res[cand]))
best = min(res, key=lambda c: res[c]["all"]["diff"]) if res else None
if best:
    r = res[best]
    adopt = r["all"]["ci95"][1] < 0 and r["2026"]["diff"] <= 0
    print("DECISION:", "ADOPT " + best if adopt else "KEEP V9E3", json.dumps(r["all"]), "2026", r["2026"]["diff"])
lv = D / "v10_lv.log"
if lv.exists():
    print("Las Vegas check:\n" + lv.read_text(encoding="utf-8", errors="ignore"))
