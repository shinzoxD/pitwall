"""Brute-force causality check of V6 earlier-lap sector/speed-trap features."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v6  # noqa: E402
from pitwall_bench.forecast import _clean  # noqa: E402

feat = v6.build_v6(L.ORIGINAL, "original")
raw = pd.read_parquet(L.ORIGINAL)
vals = v6.raw_lap_values(raw.session_key.unique())
raw = raw.merge(vals, on=["session_key", "driver_number", "lap_number"], how="left")
raw["date_start"] = pd.to_datetime(raw.date_start, utc=True)
raw["avail"] = pd.to_datetime(raw.available_at, utc=True)
rng = np.random.default_rng(3)
sample = feat.iloc[rng.choice(len(feat), 300, replace=False)]
bad = checked = 0
for _, row in sample.iterrows():
    sk, d, lap = row.row_id.split(":")
    g = raw.loc[raw.session_key.eq(int(sk)) & raw.driver_number.eq(int(d))].sort_values(["date_start", "lap_number"])
    start = g.loc[g.lap_number.eq(int(lap)), "date_start"].iloc[0]
    hist = [r for r in g.to_dict("records") if r["lap_number"] < int(lap) and pd.notna(r["avail"])
            and r["avail"] <= start and _clean(r)]
    for col, name in (("st_speed", "st"), ("duration_sector_1", "s1"), ("duration_sector_3", "s3")):
        expect = np.nan
        if hist:
            series = np.array([r[col] for r in hist[-5:]], dtype=float)
            if np.isfinite(hist[-1][col]) and np.isfinite(series).sum() >= 2:
                expect = hist[-1][col] - np.nanmedian(series)
        got = row[f"{name}_last_vs_med5"]
        checked += 1
        if not ((np.isnan(expect) and np.isnan(got)) or np.isclose(expect, got)):
            bad += 1
    # the current lap's own values must not be reachable: no history lap may start at/after `start`
    assert all(r["date_start"] < start for r in hist)
print({"checked": checked, "mismatches": bad})
