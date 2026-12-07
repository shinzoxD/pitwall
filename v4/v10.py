"""V10 candidate features from OpenF1 car_data (speed/throttle/brake/gear/rpm, ~4 Hz), causal.

Per completed lap, telemetry samples between the lap's start and end are summarised:
  vmax        top speed (km/h)
  fullthr     share of samples at full throttle (>= 98 %)
  coast       share of samples off throttle (< 5 %) and off brake   -> lift-and-coast (energy saving)
  clip        share of full-throttle top-gear samples where speed is falling (> 1 km/h per sample)
              -> electrical energy running out at the end of straights ("clipping")
  brake       share of samples on the brake
  vmean       mean speed
A lap's summary is treated as published with the lap itself (same `available_at` as its duration,
as for the V6 sector/speed-trap values). Features for a target lap use only earlier clean laps
published at or before its start; the target lap's own telemetry is never used.
Value 104 is the OpenF1 sentinel for an invalid throttle/brake reading and is dropped.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
from pitwall_bench.forecast import _clean  # noqa: E402

CAR_DIR = L.ROOT / "artifacts/datasets/car_data-v10"
STATS = ["vmax", "fullthr", "coast", "clip", "brake", "vmean"]
TEL10_FEATURES = ([f"t_{s}_last_vs_med5" for s in STATS]
                  + ["t_coast_med5_vs_field", "t_clip_med5_vs_field", "t_vmax_med5_vs_field", "t_coast_last"])


def _sec(s) -> np.ndarray:
    """UTC timestamps -> float seconds, independent of the stored resolution (ns from JSON, us from CSV)."""
    return pd.to_datetime(s, utc=True).dt.as_unit("ns").astype("int64").to_numpy() / 1e9


def lap_stats_for_driver(car: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    """car: one driver's car_data in one session; laps: that driver's laps (date_start, lap_duration)."""
    car = car.loc[(car.throttle <= 100) & (car.brake <= 100)].sort_values("date")
    t = _sec(car.date)
    sp, th, br, gr = (car[c].to_numpy(float) for c in ["speed", "throttle", "brake", "n_gear"])
    dv = np.r_[np.nan, np.diff(sp)]
    start = _sec(laps.date_start)
    dur = pd.to_numeric(laps.lap_duration, errors="coerce").to_numpy(float)
    rows = []
    for ln, s, d in zip(laps.lap_number.to_numpy(), start, dur):
        v = dict.fromkeys(STATS, np.nan)
        if np.isfinite(s) and np.isfinite(d) and d > 0:
            a, b = np.searchsorted(t, s), np.searchsorted(t, s + d)
            if b - a >= d:  # at least ~1 sample per second of the lap
                spd, thr, brk, gear, dvs = sp[a:b], th[a:b], br[a:b], gr[a:b], dv[a:b]
                full = thr >= 98
                v["vmax"] = float(spd.max())
                v["fullthr"] = float(full.mean())
                v["coast"] = float(((thr < 5) & (brk == 0)).mean())
                top = full & (gear >= 7)
                v["clip"] = float((dvs[top] < -1).mean()) if top.sum() >= 10 else np.nan
                v["brake"] = float((brk > 0).mean())
                v["vmean"] = float(spd.mean())
        rows.append({"lap_number": int(ln), **v})
    return pd.DataFrame(rows)


def lap_stats(raw: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (sk, drv), g in raw.groupby(["session_key", "driver_number"], sort=False):
        f = CAR_DIR / str(int(sk)) / f"{int(drv)}.parquet"
        if not f.exists():
            continue
        car = pd.read_parquet(f)
        if car.empty:
            continue
        s = lap_stats_for_driver(car, g)
        s["session_key"], s["driver_number"] = int(sk), int(drv)
        out.append(s)
    cols = ["session_key", "driver_number", "lap_number", *STATS]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


def _features(raw: pd.DataFrame, feat: pd.DataFrame, stats: pd.DataFrame | None = None) -> pd.DataFrame:
    data = raw.copy()
    data["driver_number"] = pd.to_numeric(data.driver_number).astype(int)
    data["session_key"] = pd.to_numeric(data.session_key).astype(int)
    if stats is None:
        stats = lap_stats(data)
    data = data.drop(columns=[c for c in STATS if c in data.columns]).merge(
        stats, on=["session_key", "driver_number", "lap_number"], how="left", validate="one_to_one")
    data["date_start"] = pd.to_datetime(data.date_start, utc=True, errors="coerce")
    end = data.date_start + pd.to_timedelta(pd.to_numeric(data.lap_duration, errors="coerce"), unit="s")
    data["avail"] = pd.to_datetime(data.available_at, utc=True, errors="coerce").fillna(end)
    data["row_id"] = (data.session_key.astype(str) + ":" + data.driver_number.astype(str) + ":"
                      + data.lap_number.astype(str))
    out = {}
    for _, g in data.groupby(["session_key", "driver_number"], sort=False):
        recs = g.sort_values(["date_start", "lap_number"], kind="stable").to_dict("records")
        for i, cur in enumerate(recs):
            hist = [r for r in recs[:i] if pd.notna(r["avail"]) and r["avail"] <= cur["date_start"]
                    and r["lap_number"] < cur["lap_number"] and _clean(r) and np.isfinite(r["vmax"])]
            v = dict.fromkeys(TEL10_FEATURES, np.nan)
            meds = {}
            if hist:
                last = hist[-1]
                for s in STATS:
                    series = np.array([r[s] for r in hist[-5:]], dtype=float)
                    if np.isfinite(series).sum() >= 1:
                        meds[s] = float(np.nanmedian(series))
                    if np.isfinite(last[s]) and np.isfinite(series).sum() >= 2:
                        v[f"t_{s}_last_vs_med5"] = float(last[s] - np.nanmedian(series))
                v["t_coast_last"] = float(last["coast"])
            v["_meds"] = meds
            out[cur["row_id"]] = v
    tel = pd.DataFrame.from_dict(out, orient="index").reindex(feat.row_id)
    meds = tel.pop("_meds").to_numpy()
    starts = L._secs(feat.prediction_time)
    f = feat.reset_index(drop=True)
    for s in ["coast", "clip", "vmax"]:
        mine = np.array([m.get(s, np.nan) if isinstance(m, dict) else np.nan for m in meds])
        rel = np.full(len(f), np.nan)
        for _, idx in f.groupby("session_key").indices.items():
            o = idx[np.argsort(starts[idx], kind="stable")]
            latest = {}
            for k in o:  # each row sees other cars' latest earlier rows only
                others = [val for d, val in latest.items() if d != f.driver_number.iat[k] and np.isfinite(val)]
                if np.isfinite(mine[k]) and len(others) >= 3:
                    rel[k] = mine[k] - np.median(others)
                latest[f.driver_number.iat[k]] = mine[k]
        tel[f"t_{s}_med5_vs_field"] = rel
    return tel[TEL10_FEATURES].reset_index(drop=True)


def build_v10(path: Path, name: str) -> pd.DataFrame:
    import v9
    feat = v9.build_v9(path, name)
    cache = L.CACHE / f"{name}_v10car.parquet"
    if cache.exists():
        extra = pd.read_parquet(cache)
    else:
        t0 = time.perf_counter()
        extra = _features(pd.read_parquet(path), feat)
        extra.to_parquet(cache, index=False)
        print(f"built v10 car-data features for {name}: {time.perf_counter() - t0:.1f}s", flush=True)
    return pd.concat([feat, extra], axis=1)
