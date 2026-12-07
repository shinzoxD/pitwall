"""V7 candidate: straight-line speed relative to the cars ahead/behind on the road (causal).

Car ahead = other driver who most recently started the same lap at or before our start (as in
V4b). Car behind = driver who followed us across the line on the previous lap. Each car's
'straight-line speed' is the median speed-trap speed of its last five published clean laps,
computed at that car's own (earlier) lap start.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v6  # noqa: E402

V7_FEATURES = ["ahead_st_delta", "behind_st_delta", "ahead_s1_last_vs_med5"]


def _road_speed(raw: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    tel = v6._telemetry(raw, feat, keep_st_med5=True)
    info = pd.DataFrame({"row_id": feat.row_id.to_numpy(), "st_med5": tel["_st_med5"].to_numpy(),
                         "s1_last": tel["s1_last_vs_med5"].to_numpy()}).set_index("row_id")
    r = raw.copy()
    r["row_id"] = r.session_key.astype(str) + ":" + r.driver_number.astype(str) + ":" + r.lap_number.astype(str)
    r["t"] = L._secs(r.date_start)
    r = r.join(info, on="row_id")
    pos = pd.Series(np.arange(len(feat)), index=feat.row_id)
    out = {c: np.full(len(feat), np.nan) for c in V7_FEATURES}
    behind_prev = {}
    for skey, sess in r.dropna(subset=["t"]).groupby("session_key"):
        for lapno, lap in sess.groupby("lap_number"):
            lap = lap.sort_values("t", kind="stable")
            st, s1 = lap.st_med5.to_numpy(float), lap.s1_last.to_numpy(float)
            ids, drv = lap.row_id.to_numpy(), lap.driver_number.to_numpy()
            for k in range(len(lap)):
                if k + 1 < len(lap):
                    behind_prev[(skey, drv[k], lapno + 1)] = st[k + 1] - st[k]
                i = pos.get(ids[k])
                if i is None or k == 0:
                    continue
                out["ahead_st_delta"][i] = st[k - 1] - st[k]
                out["ahead_s1_last_vs_med5"][i] = s1[k - 1]
    for i, (skey, d, lapno) in enumerate(zip(feat.session_key, feat.driver_number, feat.lap_number)):
        hit = behind_prev.get((skey, int(d) if str(d).isdigit() else d, lapno))
        if hit is not None:
            out["behind_st_delta"][i] = hit
    return pd.DataFrame(out)


def build_v7(path: Path, name: str) -> pd.DataFrame:
    feat = v6.build_v6(path, name)
    cache = L.CACHE / f"{name}_v7road.parquet"
    if cache.exists():
        extra = pd.read_parquet(cache)
    else:
        t = time.perf_counter()
        extra = _road_speed(pd.read_parquet(path), feat)
        extra.to_parquet(cache, index=False)
        print(f"built v7 road-speed features for {name}: {time.perf_counter() - t:.1f}s", flush=True)
    return pd.concat([feat, extra], axis=1)
