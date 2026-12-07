"""Where does V8E3 (dev walk-forward predictions) still miss? Bias + MAE by candidate signals."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v6  # noqa: E402
import v8  # noqa: E402

HERE = Path(__file__).resolve().parent
p = pd.read_parquet(HERE / "dev_v5" / "v8e3_blend.parquet")
feat = pd.concat([v8.build_v8(L.ORIGINAL, "original"), v8.build_v8(L.EXTERNAL, "external2026")], ignore_index=True)
raw = pd.concat([pd.read_parquet(L.ORIGINAL), pd.read_parquet(L.EXTERNAL)], ignore_index=True)
d = p[["row_id", "prediction"]].merge(feat, on="row_id")
d["err"] = d.target_lap_time - d.prediction
d["ae"] = d.err.abs()
keys = set(d.session_key.astype(int))

# --- time since the most recent neutralized lap ended (any driver), causal
raw["lap_end_s"] = L._secs(raw.lap_end_time)
d["cut_s"] = L._secs(d.prediction_time)
d["since_neut"] = np.nan
d["neut_laps_total"] = np.nan
for sk, idx in d.groupby("session_key").indices.items():
    r = raw.loc[raw.session_key.eq(sk) & raw.is_neutralized.astype(bool)]
    ends = np.sort(r.lap_end_s.dropna().to_numpy())
    if not len(ends):
        continue
    cut = d.cut_s.to_numpy()[idx]
    k = np.searchsorted(ends, cut, side="right")
    val = np.where(k > 0, cut - ends[np.maximum(k - 1, 0)], np.nan)
    d.loc[d.index[idx], "since_neut"] = val

# --- race control: blue flags for the driver, DRS state
rc_rows = []
for base in v6.RAW_DIRS:
    if not base.exists():
        continue
    for path in base.glob("*/*/race_control.json"):
        if path.parent.name.isdigit() and int(path.parent.name) in keys:
            for m in json.loads(path.read_text(encoding="utf-8")):
                rc_rows.append({"session_key": int(path.parent.name), "date": m.get("date"), "flag": m.get("flag"),
                                "category": m.get("category"), "driver_number": m.get("driver_number"),
                                "message": str(m.get("message", ""))})
rc = pd.DataFrame(rc_rows)
rc["t"] = L._secs(pd.to_datetime(rc.date, utc=True, format="ISO8601"))
d["blue_recent"] = 0
d["drs_on"] = np.nan
for sk, idx in d.groupby("session_key").indices.items():
    s = rc.loc[rc.session_key.eq(sk)]
    blue = s.loc[s.flag.eq("BLUE")]
    drs = s.loc[s.category.eq("Drs")].sort_values("t")
    sub = d.iloc[idx]
    cut = sub.cut_s.to_numpy()
    b = np.zeros(len(sub))
    for drv, bi in sub.groupby("driver_number").indices.items():
        bt = np.sort(blue.loc[blue.driver_number.astype(float).eq(float(drv)), "t"].to_numpy())
        c = cut[bi]
        b[bi] = np.searchsorted(bt, c, side="right") - np.searchsorted(bt, c - 120, side="right")
    d.loc[d.index[idx], "blue_recent"] = b
    if len(drs):
        dt = drs.t.to_numpy()
        on = drs.message.str.upper().str.contains("ENABLED").to_numpy()
        k = np.searchsorted(dt, cut, side="right")
        d.loc[d.index[idx], "drs_on"] = np.where(k > 0, on[np.maximum(k - 1, 0)], np.nan)


def table(col, bins=None):
    g = d.copy()
    if bins is not None:
        g[col] = pd.cut(g[col], bins)
    t = g.groupby(col, observed=True).agg(n=("ae", "size"), mae=("ae", "mean"), bias=("err", "mean"))
    print(f"\n== {col}\n", t.round(3).to_string())


print("overall MAE", round(d.ae.mean(), 4), "bias", round(d.err.mean(), 4), "n", len(d))
table("since_neut", [0, 30, 60, 120, 240, 600, 1e9])
table("blue_recent")
table("drs_on")
table("stint_lap", [-1, 1, 2, 3, 5, 8, 15, 25, 80])
table("laps_down")
table("lap_number", [0, 3, 5, 10, 20, 40, 60, 90])
table("field_n_w1", [-1, 3, 8, 14, 25])
d["is26"] = d.session_key > 11000
table("is26")
d["ahead_close"] = pd.cut(d.ahead_gap_s, [-1, 1, 2, 4, 1e9])
table("ahead_close")
print("\nworst 2% rows share of total abs error:", round(d.ae.nlargest(int(len(d) * .02)).sum() / d.ae.sum(), 3))
w = d.nlargest(int(len(d) * .02), "ae")
print("worst rows: frac since_neut<120:", round((w.since_neut < 120).mean(), 3), "vs all", round((d.since_neut < 120).mean(), 3))
print("worst rows: mean err sign +:", round((w.err > 0).mean(), 3))
d[["row_id", "since_neut", "blue_recent", "drs_on"]].to_parquet(HERE / "dev_v5" / "err_signals.parquet", index=False)
