"""Task B (lap start + 1 s) vs Task A (lap start) on the same 48 dev races and the same 33,240 target laps.

Candidates for the Task-B recipe (both are existing recipe shapes; chosen by all-race dev MAE):
  cbB   = V10C shape (CatBoost alone + car telemetry)
  e3B   = V10E3 shape (.375 CatBoost + .375 HGB, both + telemetry, + .25 MLP on V8 features)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent / "dev_v5"


def col(f, name):
    return pd.read_parquet(D / f)[["row_id", "prediction"]].rename(columns={"prediction": name})


b = pd.read_parquet(D / "taskb_cb_v10.parquet").rename(columns={"prediction": "cbB"})
b = b.rename(columns={c: f"{c}_B" for c in ["last_clean", "median3", "median5", "mean10", "damped_drift"]})
for f, name in [("taskb_hgb_v10.parquet", "hgbB"), ("taskb_mlp_v9.parquet", "mlpB"), ("v10c_cb_v10.parquet", "cbA"),
                ("rc_it1400.parquet", "cb9A"), ("hgb_v9.parquet", "hgb9A"), ("mlp_v8.parquet", "mlp8A"),
                ("v10c_hgb_v10.parquet", "hgbA")]:
    if (D / f).exists():
        b = b.merge(col(f, name), on="row_id", how="inner")
nf = pd.read_parquet(D / "noise_floor.parquet")[["row_id", "prior_clean_last", "hind"]].rename(
    columns={"prior_clean_last": "last_clean_A"})
b = b.merge(nf, on="row_id", how="inner")
b["v9e3A"] = .375 * b.cb9A + .375 * b.hgb9A + .25 * b.mlp8A
if {"hgbB", "mlpB"} <= set(b):
    b["e3B"] = .375 * b.cbB + .375 * b.hgbB + .25 * b.mlpB
is26 = b.session_key > 11000
print("rows", len(b), "races", b.session_key.nunique())
cols = [c for c in ["last_clean_A", "v9e3A", "cbA", "last_clean_B", "damped_drift_B", "median3_B", "cbB", "hgbB", "mlpB",
                    "e3B", "hind"] if c in b]
summary = {}
for c in cols:
    e = (b.target_lap_time - b[c]).abs()
    summary[c] = {"all": round(e.mean(), 5), "2024-25": round(e[~is26].mean(), 5), "2026": round(e[is26].mean(), 5),
                  "median": round(e.median(), 4)}
    print(f"{c:15s}", json.dumps(summary[c]))


def boot(a, c, mask=None, n=10000, seed=0):
    sub = b if mask is None else b.loc[mask]
    g = pd.DataFrame({"r": sub.session_key, "ea": (sub.target_lap_time - sub[a]).abs(),
                      "eb": (sub.target_lap_time - sub[c]).abs()}).groupby("r").agg(sa=("ea", "sum"), sb=("eb", "sum"),
                                                                                   n=("ea", "size"))
    idx = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    diff = (g.sa.to_numpy()[idx].sum(1) - g.sb.to_numpy()[idx].sum(1)) / g.n.to_numpy()[idx].sum(1)
    return {"diff": round(float((g.sa.sum() - g.sb.sum()) / g.n.sum()), 5),
            "ci95": np.percentile(diff, [2.5, 97.5]).round(4).tolist(),
            "better": f"{int(((g.sa / g.n) < (g.sb / g.n)).sum())}/{len(g)}"}


pairs = [("cbB", "cbA"), ("cbB", "v9e3A"), ("cbB", "last_clean_B"), ("last_clean_B", "last_clean_A")]
if "e3B" in b:
    pairs += [("e3B", "cbB"), ("e3B", "v9e3A"), ("e3B", "last_clean_B")]
tests = {}
for a, c in pairs:
    tests[f"{a} - {c}"] = {"all": boot(a, c), "2026": boot(a, c, is26)}
    print(f"{a} - {c}:", json.dumps(tests[f"{a} - {c}"]))
cands = [c for c in ["cbB", "e3B"] if c in b]
best = min(cands, key=lambda c: summary[c]["all"])
print("SELECTED Task-B shape:", best)
# where does the timing gain land? rows whose Task-A anchor was stale (previous lap published ms after start)
stale = ~np.isclose(b.last_clean_A, b.last_clean_B)
for name, m in (("stale-in-A rows", stale), ("fresh-in-A rows", ~stale)):
    print(f"{name:16s} n {int(m.sum()):6d}  cbA {(b.target_lap_time - b.cbA)[m].abs().mean():.4f}  "
          f"cbB {(b.target_lap_time - b.cbB)[m].abs().mean():.4f}")
(D / "taskb_decide.json").write_text(json.dumps({"summary": summary, "tests": tests, "selected": best}, indent=2),
                                      encoding="utf-8")
