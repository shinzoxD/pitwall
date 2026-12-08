"""Export the data behind the public Pitwall showcase site (one JSON file).

Only honest, out-of-sample numbers go in:
* races: late-2026 races, each predicted by models trained only on earlier races. Full race with the VSC
  shim (secondary scores, vscfix_scores/). Lines: production V9E3 (with 80% ranges from the production
  calibration method, calibrated only on earlier races), the newest Task-B recipe where it exists, and
  "repeat last clean lap".
* season: the 49 development races, walk-forward (each race predicted by a model trained on earlier races
  only), V11B setup vs repeat last clean lap under the same timing.

    python v4/site_export.py <out.json>
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import intervals as I  # noqa: E402
import v4b  # noqa: E402
import v4lib as L  # noqa: E402
import vscfix_data as F  # noqa: E402

out_path = Path(sys.argv[1])
VS = HERE / "vscfix_scores"
late = pd.read_parquet(F.late_fixed())
late_sha = hashlib.sha256(F.LATE_FIXED.read_bytes()).hexdigest()[:12]

# names / team colours: the most recent 2026 driver list on disk
names = {}  # every 2026 driver list on disk, later sessions overwrite earlier ones
for dd in sorted((L.ROOT / "artifacts/datasets/drivers-v9/raw").glob("*/drivers.json"), key=lambda f: int(f.parent.name)):
    if int(dd.parent.name) < 11234:
        continue
    for d in json.loads(dd.read_text(encoding="utf-8")):
        names[str(d["driver_number"])] = {"code": d.get("name_acronym"), "name": d.get("full_name"),
                                          "team": d.get("team_name"), "colour": d.get("team_colour")}

# ---- 80% ranges for V9E3 on the late races: production method, calibrated on earlier races only
feat = pd.concat([v4b.build_v4b(L.ORIGINAL, "original"), v4b.build_v4b(L.EXTERNAL, "external2026"),
                  v4b.build_v4b(F.LATE_FIXED, f"late2026fix_{late_sha}")], ignore_index=True)
cols = ["row_id", "session_key", "target_lap_time", "prediction"]
dev = pd.read_parquet(HERE / "dev_v5" / "v9e3_blend.parquet")[cols]
late_keys = sorted(int(k) for k in late.session_key.unique())
v9 = {k: pd.read_parquet(VS / "late2026" / "frozen_recipe_v9e3" / f"{k}_predictions.parquet")
      for k in late_keys if (VS / "late2026" / "frozen_recipe_v9e3" / f"{k}_predictions.parquet").exists()}
pred = pd.concat([dev, *[p[cols] for p in v9.values()]], ignore_index=True)
pred = pred.loc[pred.row_id.isin(feat.row_id)]
order = [r for r in L.race_order(feat) if r in set(pred.session_key)]
iv = I.sequential_intervals(pred, feat, order, n_bins=4)
iv = iv.loc[iv.session_key.isin(list(v9))][["row_id", "lower80", "upper80"]]

# newest Task-B recipe per race (forecast issued 1 s into the lap)
taskb = {}
for k in late_keys:
    for name, f in [("V11B", HERE / "late2026_v11" / "frozen_recipe_v11b" / f"{k}_predictions.parquet"),
                    ("V10C-B", VS / "late2026_taskb" / "frozen_recipe_v10c_b" / f"{k}_predictions.parquet")]:
        if f.exists():
            taskb[k] = (name, pd.read_parquet(f))
            break

races = []
for k, p in v9.items():
    lp = late.loc[late.session_key.eq(k)].copy()
    p = p.merge(iv, on="row_id", how="left")
    parts = p.row_id.str.split(":")
    p["d"], p["lap"] = parts.str[1].astype(int), parts.str[2].astype(int)
    tb = None
    if k in taskb:
        tname, t = taskb[k]
        tp = t.row_id.str.split(":")
        t = t.assign(d=tp.str[1].astype(int), lap=tp.str[2].astype(int))
        tb = {"name": tname, "map": {(int(a), int(b)): float(c) for a, b, c in zip(t.d, t.lap, t.prediction)},
              "mae": float((t.target_lap_time - t.prediction).abs().mean()),
              "mae_last": float((t.target_lap_time - t.last_clean).abs().mean()), "n": int(len(t))}
    drivers = {}
    t0 = pd.to_datetime(lp.date_start, utc=True).min()
    for d, g in lp.groupby("driver_number"):
        d = int(d)
        g = g.sort_values("lap_number")
        mine = p.loc[p.d.eq(d)].set_index("lap")
        laps = []  # [lap, start s since race start, actual, forecast, last clean, lo80, hi80, task-B forecast]
        for r in g.itertuples():
            lap = int(r.lap_number)
            ts = pd.Timestamp(r.date_start)
            row = [lap, None if pd.isna(ts) else round((ts.tz_convert("UTC") - t0).total_seconds(), 1),
                   None if pd.isna(r.lap_duration) else round(float(r.lap_duration), 3)]
            if lap in mine.index:
                m = mine.loc[lap]
                row += [round(float(m.prediction), 3), round(float(m.last_clean), 3),
                        None if pd.isna(m.lower80) else round(float(m.lower80), 3),
                        None if pd.isna(m.upper80) else round(float(m.upper80), 3),
                        None if tb is None or (d, lap) not in tb["map"] else round(tb["map"][(d, lap)], 3)]
            else:
                row += [None] * 5
            laps.append(row)
        stints = (g.groupby("stint_number").agg(first=("lap_number", "min"), last=("lap_number", "max"),
                                                compound=("compound", "first")).reset_index(drop=True))
        drivers[str(d)] = {"laps": laps,
                           "pits": g.loc[g.is_pit_in_lap.astype("boolean").fillna(False), "lap_number"].astype(int).tolist(),
                           "stints": [{"from": int(s["first"]), "to": int(s["last"]), "compound": str(s["compound"])}
                                      for s in stints.to_dict("records")]}
    caution = sorted(int(x) for x in lp.loc[lp.is_neutralized.astype("boolean").fillna(False), "lap_number"].unique())
    inside = (p.target_lap_time >= p.lower80) & (p.target_lap_time <= p.upper80)
    e_m, e_b = (p.target_lap_time - p.prediction).abs(), (p.target_lap_time - p.last_clean).abs()
    # the registered V3 parser can leave a race with no scorable laps (Abu Dhabi 2026: VSC on lap 2 never "ends"),
    # in which case score_late2026.py writes no file for it
    of = HERE / "late2026" / "frozen_recipe_v9e3" / f"{k}.json"
    official = json.loads(of.read_text(encoding="utf-8")) if of.exists() else {"targets": 0}
    races.append({
        "key": k, "circuit": str(lp.circuit_short_name.iloc[0]), "country": str(lp.country_name.iloc[0]),
        "date": str(pd.Timestamp(lp.session_date.iloc[0]).date()),
        # race length = highest lap reached by at least two cars (one archive row past the flag is a quirk)
        "race_laps": int(max(lap for lap, n in lp.groupby("lap_number").driver_number.nunique().items() if n >= 2)),
        "trained_on": int(json.loads((VS / "late2026" / "frozen_recipe_v9e3" / f"{k}.json").read_text())["trained_on_races"]),
        "summary": {"n": int(len(p)), "mae": round(float(e_m.mean()), 4), "mae_last": round(float(e_b.mean()), 4),
                    "share_better": round(float((e_m < e_b).mean()), 3),
                    "within_half_s": round(float((e_m <= 0.5).mean()), 3),
                    "range80_hit": round(float(inside[p.lower80.notna()].mean()), 3),
                    "range80_width": round(float((p.upper80 - p.lower80).mean()), 2),
                    "official_v3_targets": int(official["targets"])},
        "taskb": None if tb is None else {"name": tb["name"], "mae": round(tb["mae"], 4),
                                          "mae_last": round(tb["mae_last"], 4), "n": tb["n"]},
        "caution_laps": caution, "drivers": drivers})

# ---- season: 49 dev races, walk-forward, V11B setup vs repeat last clean lap (same Task-B timing)
s = pd.read_parquet(HERE / "dev_v5" / "vscfix_extra_iterations2800_cb_v10.parquet")
meta = pd.concat([pd.read_parquet(L.ORIGINAL), pd.read_parquet(F.EXTERNAL_FIXED)], ignore_index=True)
meta = meta.groupby("session_key").agg(circuit=("circuit_short_name", "first"), country=("country_name", "first"),
                                       year=("year", "first"), date=("session_date", "first"))
season = []
for k, g in s.groupby("session_key"):
    m = meta.loc[k]
    em, eb = (g.target_lap_time - g.prediction).abs(), (g.target_lap_time - g.last_clean).abs()
    season.append({"key": int(k), "circuit": str(m.circuit), "country": str(m.country), "year": int(m.year),
                   "date": str(pd.Timestamp(m.date).date()), "n": int(len(g)),
                   "mae": round(float(em.mean()), 4), "mae_last": round(float(eb.mean()), 4)})
season.sort(key=lambda r: r["date"])
em, eb = (s.target_lap_time - s.prediction).abs(), (s.target_lap_time - s.last_clean).abs()
err = (s.target_lap_time - s.prediction).to_numpy()
hist = np.histogram(np.clip(err, -2, 2), bins=np.linspace(-2, 2, 41))
season_summary = {"races": len(season), "laps": int(len(s)), "mae": round(float(em.mean()), 4),
                  "mae_last": round(float(eb.mean()), 4), "median_ae": round(float(em.median()), 4),
                  "share_better": round(float((em < eb).mean()), 3), "within_half_s": round(float((em <= 0.5).mean()), 3),
                  "races_better": int(sum(r["mae"] < r["mae_last"] for r in season)),
                  "error_hist": {"edges": [round(float(x), 2) for x in hist[1]], "counts": [int(c) for c in hist[0]]}}

out = {"generated": pd.Timestamp.now("UTC").strftime("%Y-%m-%d"), "names": names, "races": races,
       "season": season, "season_summary": season_summary}
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out, separators=(",", ":"), default=float), encoding="utf-8")
print("wrote", out_path, out_path.stat().st_size, "bytes;", [(r["circuit"], r["summary"]) for r in races], season_summary["mae"], season_summary["mae_last"])
