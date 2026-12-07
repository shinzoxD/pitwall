"""V4b: car-ahead / traffic features layered on V4 (separate cache, V4 untouched).

The car ahead on the road for a target lap is the other driver who most recently started
the SAME lap number at or before the target's lap start (lapped/lapping cars excluded).
Its pace summary comes from its own lap-start feature row, which is computed only from
laps published before that (earlier) start, so everything stays causal.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402

AHEAD_FEATURES = ["ahead_gap_s", "ahead_pace_delta", "ahead_last_resid", "ahead_field_resid",
                  "behind_gap_s", "behind_pace_delta", "laps_down"]


def _ahead(raw: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    raw = raw.copy()
    raw["row_id"] = (raw.session_key.astype(str) + ":" + raw.driver_number.astype(str) + ":"
                     + raw.lap_number.astype(str))
    raw["t"] = L._secs(raw.date_start)
    info = feat.set_index("row_id")[["prior_clean_median_5", "prior_clean_last", "field_resid_w1"]]
    raw = raw.join(info, on="row_id")
    out = {c: np.full(len(feat), np.nan) for c in AHEAD_FEATURES}
    pos = pd.Series(np.arange(len(feat)), index=feat.row_id)
    # previous-lap order: who crossed the line right behind each driver on lap n-1
    behind_prev = {}  # (session, driver, lap n) -> (gap_s, behind_med5, behind_t_on_lap_n-1)
    for skey, sess in raw.dropna(subset=["t"]).groupby("session_key"):
        for lapno, lap in sess.groupby("lap_number"):
            lap = lap.sort_values("t", kind="stable")
            t = lap.t.to_numpy()
            med5 = lap.prior_clean_median_5.to_numpy(float)
            last = lap.prior_clean_last.to_numpy(float)
            field = lap.field_resid_w1.to_numpy(float)
            ids, drv = lap.row_id.to_numpy(), lap.driver_number.to_numpy()
            for k in range(len(lap)):
                if k + 1 < len(lap):
                    behind_prev[(skey, drv[k], lapno + 1)] = (t[k + 1] - t[k], med5[k + 1], med5[k])
                i = pos.get(ids[k])
                if i is None or k == 0:
                    continue
                # car ahead started this lap earlier, so its state is known at our start
                out["ahead_gap_s"][i] = t[k] - t[k - 1]
                out["ahead_pace_delta"][i] = med5[k - 1] - med5[k]
                out["ahead_last_resid"][i] = last[k - 1] - med5[k - 1]
                out["ahead_field_resid"][i] = field[k - 1]
    for i, (skey, d, lapno) in enumerate(zip(feat.session_key, feat.driver_number, feat.lap_number)):
        hit = behind_prev.get((skey, int(d) if str(d).isdigit() else d, lapno))
        if hit is not None:  # car that followed us across the line on the previous lap
            out["behind_gap_s"][i] = hit[0]
            out["behind_pace_delta"][i] = hit[1] - hit[2]
    gap_leader = pd.to_numeric(feat.gap_to_leader, errors="coerce").to_numpy(float)
    out["laps_down"] = np.floor(gap_leader / feat.prior_clean_median_5.to_numpy(float))
    return pd.DataFrame(out)


def build_v4b(path: Path, name: str) -> pd.DataFrame:
    feat = L.build_v4(path, name)
    cache = L.CACHE / f"{name}_ahead.parquet"
    if cache.exists():
        extra = pd.read_parquet(cache)
    else:
        t = time.perf_counter()
        extra = _ahead(pd.read_parquet(path), feat)
        extra.to_parquet(cache, index=False)
        print(f"built ahead features for {name}: {time.perf_counter() - t:.1f}s", flush=True)
    return pd.concat([feat, extra], axis=1)
