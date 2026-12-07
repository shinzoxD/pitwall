"""V5 candidate features: short-term lap trend + season/era markers (causal)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4b  # noqa: E402
import v4lib as L  # noqa: E402
from pitwall_bench.forecast import _clean  # noqa: E402

TREND_FEATURES = ["last2_delta", "last3_slope", "last_vs_prev_lap_any"]
ERA_FEATURES = ["season", "is_2026_regs", "races_into_era"]


def _trend(raw: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    data["date_start"] = pd.to_datetime(data.date_start, utc=True, errors="coerce")
    end = data.date_start + pd.to_timedelta(pd.to_numeric(data.lap_duration, errors="coerce"), unit="s")
    data["avail"] = pd.to_datetime(data.available_at, utc=True, errors="coerce").fillna(end)
    data["row_id"] = (data.session_key.astype(str) + ":" + data.driver_number.astype(str) + ":"
                      + data.lap_number.astype(str))
    out = {}
    for _, g in data.groupby(["session_key", "driver_number"], sort=False):
        g = g.sort_values(["date_start", "lap_number"], kind="stable")
        recs = g.to_dict("records")
        for i, cur in enumerate(recs):
            hist = [r for r in recs[:i] if pd.notna(r["avail"]) and r["avail"] <= cur["date_start"]
                    and r["lap_number"] < cur["lap_number"]]
            clean = [float(r["lap_duration"]) for r in hist if _clean(r)]
            v = {"last2_delta": np.nan, "last3_slope": np.nan, "last_vs_prev_lap_any": np.nan}
            if len(clean) >= 2:
                v["last2_delta"] = clean[-1] - clean[-2]
            if len(clean) >= 3:
                v["last3_slope"] = float(np.polyfit([0, 1, 2], clean[-3:], 1)[0])
            if len(hist) >= 2 and pd.notna(hist[-1]["lap_duration"]) and pd.notna(hist[-2]["lap_duration"]):
                v["last_vs_prev_lap_any"] = float(hist[-1]["lap_duration"]) - float(hist[-2]["lap_duration"])
            out[cur["row_id"]] = v
    return pd.DataFrame.from_dict(out, orient="index").reindex(feat.row_id).reset_index(drop=True)


def build_v5(path: Path, name: str) -> pd.DataFrame:
    feat = v4b.build_v4b(path, name)
    cache = L.CACHE / f"{name}_v5trend.parquet"
    if cache.exists():
        trend = pd.read_parquet(cache)
    else:
        t = time.perf_counter()
        trend = _trend(pd.read_parquet(path), feat)
        trend.to_parquet(cache, index=False)
        print(f"built v5 trend features for {name}: {time.perf_counter() - t:.1f}s", flush=True)
    feat = pd.concat([feat, trend], axis=1)
    feat["season"] = pd.to_numeric(feat.year, errors="coerce")
    feat["is_2026_regs"] = (feat.season >= 2026).astype(float)
    return feat


def add_era_counter(feat: pd.DataFrame) -> pd.DataFrame:
    """Number of races already run under the current regulation era (known before the race)."""
    order = L.race_order(feat)
    era = feat.groupby("session_key").season.first()
    counter, seen = {}, {}
    for r in order:
        e = 2026 if era[r] >= 2026 else 2022
        counter[r] = seen.get(e, 0)
        seen[e] = counter[r] + 1
    feat["races_into_era"] = feat.session_key.map(counter).astype(float)
    return feat
