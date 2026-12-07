"""How close is the model to the limit? Estimates of the error that remains even WITH future information.

On the 48 dev races (same targets as V9E3), sklearn HGB walk-forward with the V9 features (production
learner, control = dev_v5/hgb_v9.parquet), plus hindsight features that no forecast can have:
  next_vs_anchor       the driver's next clean lap in the same stint minus the last clean lap (anchor)
  prev_next_mean       mean of the previous and next clean laps minus the anchor
  field_same_lap       median over other cars of (their clean lap overlapping this lap - their median-5)
                       -> wind / grip / temperature conditions on this very lap
Also a two-sided smoother (mean of the driver's previous and next clean laps in the stint).
What even the hindsight model cannot explain is close to lap-to-lap randomness (driver execution,
a lock-up, traffic, timing noise). Writes dev_v5/noise_floor.parquet.

    python v4/noise_floor.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import v9  # noqa: E402

HIND = ["next_vs_anchor", "prev_next_mean", "field_same_lap", "field_same_lap_n"]


def hindsight(feat: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    r = raw.copy()
    r["row_id"] = r.session_key.astype(str) + ":" + r.driver_number.astype(str) + ":" + r.lap_number.astype(str)
    stint = r.set_index("row_id").stint_number
    f = feat[["row_id", "session_key", "driver_number", "lap_number", "target_eligible", "target_lap_time",
              "prior_clean_last", "prior_clean_median_5", "prediction_time"]].copy()
    f["stint"] = f.row_id.map(stint)
    f["lap_number"] = pd.to_numeric(f.lap_number)
    out = pd.DataFrame(index=f.index, columns=HIND, dtype=float)
    clean = f.loc[f.target_eligible]
    for (sk, d), g in clean.groupby(["session_key", "driver_number"]):
        g = g.sort_values("lap_number")
        laps, st, y = g.lap_number.to_numpy(), g.stint.to_numpy(), g.target_lap_time.to_numpy(float)
        for i, idx in enumerate(g.index):
            anchor = f.at[idx, "prior_clean_last"]
            nxt = i + 1 < len(g) and st[i + 1] == st[i] and laps[i + 1] - laps[i] <= 2
            prv = i > 0 and st[i - 1] == st[i] and laps[i] - laps[i - 1] <= 2
            if nxt:
                out.at[idx, "next_vs_anchor"] = y[i + 1] - anchor
            if nxt and prv:
                out.at[idx, "prev_next_mean"] = (y[i + 1] + y[i - 1]) / 2 - anchor
    # field on the same lap: other cars' clean laps starting within +-half a lap of this lap's start
    clean = clean.assign(res=clean.target_lap_time - clean.prior_clean_median_5,
                         t=L._secs(clean.prediction_time))
    for sk, g in clean.groupby("session_key"):
        t, res, drv = g.t.to_numpy(), g.res.to_numpy(float), g.driver_number.to_numpy()
        half = np.nanmedian(g.target_lap_time) / 2
        o = np.argsort(t)
        ts = t[o]
        for k, idx in enumerate(g.index):
            a, b = np.searchsorted(ts, t[k] - half), np.searchsorted(ts, t[k] + half)
            sel = o[a:b]
            sel = sel[(drv[sel] != drv[k]) & np.isfinite(res[sel])]
            out.at[idx, "field_same_lap_n"] = len(sel)
            if len(sel) >= 3:
                out.at[idx, "field_same_lap"] = float(np.median(res[sel]))
    return out


def main():
    o, x = v9.build_v9(L.ORIGINAL, "original"), v9.build_v9(L.EXTERNAL, "external2026")
    feat = pd.concat([o, x], ignore_index=True)
    raw = pd.concat([pd.read_parquet(L.ORIGINAL), pd.read_parquet(L.EXTERNAL)], ignore_index=True)
    t0 = time.perf_counter()
    h = hindsight(feat, raw)
    feat = pd.concat([feat, h], axis=1)
    print("hindsight features built", f"{time.perf_counter() - t0:.0f}s",
          {c: round(float(feat.loc[feat.target_eligible, c].notna().mean()), 3) for c in HIND}, flush=True)
    cfg = json.loads((HERE / "frozen_recipe_v9e3.json").read_text(encoding="utf-8"))["config"]
    cfg_h = {**cfg, "extra_numeric": cfg["extra_numeric"] + HIND}
    elig = feat.loc[feat.target_eligible].copy()
    races = L.race_order(o)[-29:] + L.race_order(x)
    preds = []
    for r in races:
        te = elig.loc[elig.session_key.eq(r)]
        if te.empty:
            continue
        tr = elig.loc[elig.session_date < te.session_date.min()]
        m, num, cats = L.hgb_fit(tr, cfg_h, 17)
        p = L.base_values(te, cfg_h) + m.predict(L.hgb_frame(te, num, cats))
        preds.append(te[["row_id", "session_key", "target_lap_time", "prior_clean_last", *HIND]].assign(hind=p))
        print(r, f"{time.perf_counter() - t0:.0f}s", flush=True)
    d = pd.concat(preds, ignore_index=True)
    d["smooth2"] = d.prior_clean_last + d.prev_next_mean
    ctrl = pd.read_parquet(HERE / "dev_v5" / "hgb_v9.parquet")[["row_id", "prediction"]].rename(columns={"prediction": "hgb9"})
    v9e3 = pd.read_parquet(HERE / "dev_v5" / "v9e3_blend.parquet")[["row_id", "prediction"]].rename(columns={"prediction": "v9e3"})
    d = d.merge(ctrl, on="row_id").merge(v9e3, on="row_id")
    d.to_parquet(HERE / "dev_v5" / "noise_floor.parquet", index=False)
    is26 = d.session_key > 11000
    for tag, part in (("all", d), ("2024-25", d.loc[~is26]), ("2026", d.loc[is26])):
        res = {c: round(float((part.target_lap_time - part[c]).abs().mean()), 4)
               for c in ["prior_clean_last", "hgb9", "v9e3", "hind"]}
        sm = part.loc[part.smooth2.notna()]
        res["smooth2 (subset n=%d)" % len(sm)] = round(float((sm.target_lap_time - sm.smooth2).abs().mean()), 4)
        res["v9e3 on same subset"] = round(float((sm.target_lap_time - sm.v9e3).abs().mean()), 4)
        res["median_abs v9e3 / hind"] = (round(float((part.target_lap_time - part.v9e3).abs().median()), 4),
                                         round(float((part.target_lap_time - part.hind).abs().median()), 4))
        print(tag, json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
