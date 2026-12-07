"""V8 candidate: fresh-tyre features for early-stint laps (causal).

* stint_clean_n            clean laps already published in the CURRENT stint
* stint_last_vs_anchor     last clean lap in the current stint minus the last clean lap overall
                           (0 when the anchor is already from this stint; NaN if none yet)
* field_pit_gain           median over OTHER drivers' tyre changes completed earlier in this race of
                           (first two clean laps on the new set) - (last two clean laps on the old set);
                           a change counts once both new-set laps are published before our lap start
* field_pit_gain_n         how many such changes were available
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

V8_FEATURES = ["stint_clean_n", "stint_last_vs_anchor", "field_pit_gain", "field_pit_gain_n"]


def _fresh(raw: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    data["date_start"] = pd.to_datetime(data.date_start, utc=True, errors="coerce")
    end = data.date_start + pd.to_timedelta(pd.to_numeric(data.lap_duration, errors="coerce"), unit="s")
    data["avail"] = pd.to_datetime(data.available_at, utc=True, errors="coerce").fillna(end)
    data["row_id"] = (data.session_key.astype(str) + ":" + data.driver_number.astype(str) + ":"
                      + data.lap_number.astype(str))
    own, changes = {}, []
    for (sk, d), g in data.groupby(["session_key", "driver_number"], sort=False):
        recs = g.sort_values(["date_start", "lap_number"], kind="stable").to_dict("records")
        clean = [r for r in recs if _clean(r)]
        # completed tyre changes (old stint's last two clean laps -> new stint's first two clean laps)
        for i in range(1, len(clean)):
            if clean[i]["stint_number"] != clean[i - 1]["stint_number"]:
                old = [r for r in clean[:i] if r["stint_number"] == clean[i - 1]["stint_number"]][-2:]
                new = [r for r in clean[i:] if r["stint_number"] == clean[i]["stint_number"]][:2]
                if len(old) == 2 and len(new) == 2 and pd.notna(new[1]["avail"]):
                    changes.append({"session_key": sk, "driver_number": d, "known_at": new[1]["avail"],
                                    "gain": float(np.mean([r["lap_duration"] for r in new])
                                                  - np.mean([r["lap_duration"] for r in old]))})
        for i, cur in enumerate(recs):
            hist = [r for r in recs[:i] if pd.notna(r["avail"]) and r["avail"] <= cur["date_start"]
                    and r["lap_number"] < cur["lap_number"] and _clean(r)]
            in_stint = [r for r in hist if r.get("stint_number") == cur.get("stint_number")]
            v = {"stint_clean_n": float(len(in_stint)), "stint_last_vs_anchor": np.nan}
            if in_stint and hist:
                v["stint_last_vs_anchor"] = float(in_stint[-1]["lap_duration"] - hist[-1]["lap_duration"])
            own[cur["row_id"]] = v
    ch = pd.DataFrame(changes)
    out = pd.DataFrame.from_dict(own, orient="index").reindex(feat.row_id).reset_index(drop=True)
    gain, n = np.full(len(feat), np.nan), np.zeros(len(feat))
    if len(ch):
        ch["t"] = L._secs(ch.known_at)
        starts = L._secs(feat.prediction_time)
        by_sess = {k: g for k, g in ch.groupby("session_key")}
        for i, (sk, d) in enumerate(zip(feat.session_key, feat.driver_number)):
            g = by_sess.get(sk)
            if g is None:
                continue
            ok = (g.t.to_numpy() <= starts[i]) & (g.driver_number.astype(str).to_numpy() != str(d))
            n[i] = ok.sum()
            if ok.any():
                gain[i] = float(np.median(g.gain.to_numpy()[ok]))
    out["field_pit_gain"], out["field_pit_gain_n"] = gain, n
    return out[V8_FEATURES]


def build_v8(path: Path, name: str) -> pd.DataFrame:
    import v7
    feat = v7.build_v7(path, name)
    cache = L.CACHE / f"{name}_v8fresh.parquet"
    if cache.exists():
        extra = pd.read_parquet(cache)
    else:
        t = time.perf_counter()
        extra = _fresh(pd.read_parquet(path), feat)
        extra.to_parquet(cache, index=False)
        print(f"built v8 fresh-tyre features for {name}: {time.perf_counter() - t:.1f}s", flush=True)
    return pd.concat([feat, extra], axis=1)
