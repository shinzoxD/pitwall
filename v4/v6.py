"""V6 candidate features from earlier laps' sector times and speed traps (causal).

The raw OpenF1 lap records carry duration_sector_1..3 and i1/i2/st speed-trap speeds. They are
treated as published with the lap itself (same `available_at` as lap_duration), and only laps
published at or before the target lap's start are used. The current lap's values are never used.
In 2026 these expose energy deployment/harvesting differences between laps and cars.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v5  # noqa: E402
from pitwall_bench.forecast import _clean  # noqa: E402

RAW_DIRS = [L.ROOT / "data/raw", L.ROOT / "artifacts/datasets/season-2026-external/raw",
            L.ROOT / "artifacts/datasets/season-2026-late-v3/raw"]
SPEEDS = ["st_speed", "i1_speed", "i2_speed"]
SECTORS = ["duration_sector_1", "duration_sector_2", "duration_sector_3"]
TELEMETRY_FEATURES = ["st_last_vs_med5", "i1_last_vs_med5", "i2_last_vs_med5",
                      "s1_last_vs_med5", "s2_last_vs_med5", "s3_last_vs_med5",
                      "st_med5_vs_field", "st_last_vs_prev"]


def raw_lap_values(session_keys) -> pd.DataFrame:
    rows = []
    wanted = {int(k) for k in session_keys}
    for base in RAW_DIRS:
        if not base.exists():
            continue
        for path in base.glob("*/*/laps.json"):
            if not path.parent.name.isdigit() or int(path.parent.name) not in wanted:
                continue
            for r in json.loads(path.read_text(encoding="utf-8")):
                rows.append({"session_key": int(r["session_key"]), "driver_number": int(r["driver_number"]),
                             "lap_number": int(r["lap_number"]), **{c: r.get(c) for c in SPEEDS + SECTORS}})
    out = pd.DataFrame(rows).drop_duplicates(["session_key", "driver_number", "lap_number"], keep="last")
    for c in SPEEDS + SECTORS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _telemetry(raw: pd.DataFrame, feat: pd.DataFrame, keep_st_med5: bool = False) -> pd.DataFrame:
    """Use sector/speed columns from `raw` when supplied (live use), else the cached archive."""
    data = raw.copy()
    data["driver_number"] = pd.to_numeric(data.driver_number).astype(int)
    if not set(SPEEDS + SECTORS) <= set(data.columns):
        vals = raw_lap_values(raw.session_key.unique())
        data = data.drop(columns=[c for c in SPEEDS + SECTORS if c in data.columns])
        data = data.merge(vals, on=["session_key", "driver_number", "lap_number"], how="left", validate="one_to_one")
    data["date_start"] = pd.to_datetime(data.date_start, utc=True, errors="coerce")
    end = data.date_start + pd.to_timedelta(pd.to_numeric(data.lap_duration, errors="coerce"), unit="s")
    data["avail"] = pd.to_datetime(data.available_at, utc=True, errors="coerce").fillna(end)
    data["row_id"] = (data.session_key.astype(str) + ":" + data.driver_number.astype(str) + ":"
                      + data.lap_number.astype(str))
    out = {}
    # per-driver features
    for _, g in data.groupby(["session_key", "driver_number"], sort=False):
        recs = g.sort_values(["date_start", "lap_number"], kind="stable").to_dict("records")
        for i, cur in enumerate(recs):
            hist = [r for r in recs[:i] if pd.notna(r["avail"]) and r["avail"] <= cur["date_start"]
                    and r["lap_number"] < cur["lap_number"] and _clean(r)]
            v = dict.fromkeys(TELEMETRY_FEATURES, np.nan)
            if hist:
                last = hist[-1]
                for col, name in (("st_speed", "st"), ("i1_speed", "i1"), ("i2_speed", "i2"),
                                  ("duration_sector_1", "s1"), ("duration_sector_2", "s2"), ("duration_sector_3", "s3")):
                    series = np.array([r[col] for r in hist[-5:]], dtype=float)
                    if np.isfinite(last[col]) and np.isfinite(series).sum() >= 2:
                        v[f"{name}_last_vs_med5"] = float(last[col] - np.nanmedian(series))
                if len(hist) >= 2 and np.isfinite(last["st_speed"]) and np.isfinite(hist[-2]["st_speed"]):
                    v["st_last_vs_prev"] = float(last["st_speed"] - hist[-2]["st_speed"])
                st5 = np.array([r["st_speed"] for r in hist[-5:]], dtype=float)
                v["_st_med5"] = float(np.nanmedian(st5)) if np.isfinite(st5).any() else np.nan
            out[cur["row_id"]] = v
    tel = pd.DataFrame.from_dict(out, orient="index")
    # straight-line speed vs the field: own median-5 top speed minus the median over other cars'
    # most recent median-5 top speeds known at this lap start
    tel = tel.reindex(feat.row_id)
    st_med = tel["_st_med5"].to_numpy()
    starts = L._secs(feat.prediction_time)
    rel = np.full(len(feat), np.nan)
    f = feat.reset_index(drop=True)
    for _, idx in f.groupby("session_key").indices.items():
        o = idx[np.argsort(starts[idx], kind="stable")]
        latest = {}
        for k in o:  # rows in start order: each row sees other cars' latest earlier rows
            others = [val for d, val in latest.items() if d != f.driver_number.iat[k] and np.isfinite(val)]
            if np.isfinite(st_med[k]) and len(others) >= 3:
                rel[k] = st_med[k] - np.median(others)
            latest[f.driver_number.iat[k]] = st_med[k]
    tel["st_med5_vs_field"] = rel
    cols = TELEMETRY_FEATURES + (["_st_med5"] if keep_st_med5 else [])
    return tel[cols].reset_index(drop=True)


def build_v6(path: Path, name: str) -> pd.DataFrame:
    feat = v5.build_v5(path, name)
    cache = L.CACHE / f"{name}_v6tel.parquet"
    if cache.exists():
        tel = pd.read_parquet(cache)
    else:
        t = time.perf_counter()
        tel = _telemetry(pd.read_parquet(path), feat)
        tel.to_parquet(cache, index=False)
        print(f"built v6 telemetry features for {name}: {time.perf_counter() - t:.1f}s", flush=True)
    return pd.concat([feat, tel], axis=1)
