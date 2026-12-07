"""V9 candidate: race-control features (causal: only messages timed at or before the lap start).

* blue_n_120        blue flags shown to THIS driver in the 120 s before lap start (being lapped)
* blue_n_race       blue flags shown to this driver so far in the race (backmarker indicator)
* since_blue        seconds since this driver's latest blue flag (NaN if none yet)
* field_blue_60     blue flags shown to anyone in the last 60 s (lapping traffic on track)
* since_caution_end seconds since the latest SC / VSC / yellow / red period ended (V3 control parser)
* drs_on            DRS state from the latest DRS message (1 enabled, 0 disabled, NaN none; 2026 has no DRS)

Error analysis on V8E3 dev predictions (err_analysis.py): rows with a recent blue flag have
MAE ~1.0 s vs 0.39 s and +0.5 s bias; the first 30 s after a caution period MAE 0.76 s.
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
import v6  # noqa: E402
from pitwall_bench import data as D  # noqa: E402

RC_FEATURES = ["blue_n_120", "blue_n_race", "since_blue", "field_blue_60", "since_caution_end", "drs_on"]


def race_control(session_keys) -> dict[int, list[dict]]:
    wanted = {int(k) for k in session_keys}
    out = {}
    for base in v6.RAW_DIRS:
        if not base.exists():
            continue
        for path in base.glob("*/*/race_control.json"):
            if path.parent.name.isdigit() and int(path.parent.name) in wanted:
                out[int(path.parent.name)] = json.loads(path.read_text(encoding="utf-8"))
    return out


def _t(values) -> np.ndarray:
    return L._secs(pd.to_datetime(pd.Series(values, dtype="object"), utc=True, format="ISO8601"))


def session_rc_features(messages: list[dict], drivers: np.ndarray, cut: np.ndarray) -> dict[str, np.ndarray]:
    """Features for rows (driver, lap-start time in epoch s) of one session from its messages."""
    n = len(cut)
    out = {k: np.full(n, np.nan) for k in RC_FEATURES}
    msgs = [m for m in messages if m.get("date")]
    t = _t([m["date"] for m in msgs]) if msgs else np.array([])
    flag = np.array([str(m.get("flag") or "").upper() for m in msgs])
    cat = np.array([str(m.get("category") or "") for m in msgs])
    txt = np.array([str(m.get("message") or "").upper() for m in msgs])
    drv = np.array([float(m["driver_number"]) if m.get("driver_number") is not None else np.nan for m in msgs])
    blue = flag == "BLUE"
    bt_all = np.sort(t[blue])
    out["field_blue_60"] = (np.searchsorted(bt_all, cut, side="right")
                            - np.searchsorted(bt_all, cut - 60, side="right")).astype(float)
    for d in np.unique(drivers):
        rows = np.flatnonzero(drivers == d)
        bt = np.sort(t[blue & (drv == float(d))])
        c = cut[rows]
        hi = np.searchsorted(bt, c, side="right")
        out["blue_n_120"][rows] = hi - np.searchsorted(bt, c - 120, side="right")
        out["blue_n_race"][rows] = hi
        if len(bt):
            out["since_blue"][rows] = np.where(hi > 0, c - bt[np.maximum(hi - 1, 0)], np.nan)
    drs = np.flatnonzero(cat == "Drs")
    if len(drs):
        order = drs[np.argsort(t[drs], kind="stable")]
        k = np.searchsorted(t[order], cut, side="right")
        state = np.array([1.0 if "ENABLED" in txt[i] else 0.0 if "DISABLED" in txt[i] else np.nan for i in order])
        out["drs_on"] = np.where(k > 0, state[np.maximum(k - 1, 0)], np.nan)
    ends = []
    if msgs:
        for start, end in D.control_history(msgs)["intervals"]:
            if end is not None and pd.notna(end) and end.year < 2100:
                ends.append(end)
    if ends:
        e = np.sort(_t([x.isoformat() for x in ends]))
        k = np.searchsorted(e, cut, side="right")
        out["since_caution_end"] = np.where(k > 0, cut - e[np.maximum(k - 1, 0)], np.nan)
    return out


def _rc(feat: pd.DataFrame, rc: dict[int, list[dict]] | None = None) -> pd.DataFrame:
    """rc: {session_key: race-control messages}; default loads the archived raw files.
    For live use pass the messages received so far (only those timed before each lap start are used)."""
    if rc is None:
        rc = race_control(feat.session_key.unique())
    out = {k: np.full(len(feat), np.nan) for k in RC_FEATURES}
    cut_all = L._secs(feat.prediction_time)
    for sk, idx in feat.groupby("session_key").indices.items():
        f = session_rc_features(rc.get(int(sk), []), feat.driver_number.to_numpy(float)[idx], cut_all[idx])
        for k in RC_FEATURES:
            out[k][idx] = f[k]
    return pd.DataFrame(out)


def build_v9(path: Path, name: str) -> pd.DataFrame:
    import v8
    feat = v8.build_v8(path, name)
    cache = L.CACHE / f"{name}_v9rc.parquet"
    if cache.exists():
        extra = pd.read_parquet(cache)
    else:
        t0 = time.perf_counter()
        extra = _rc(feat)
        extra.to_parquet(cache, index=False)
        print(f"built v9 race-control features for {name}: {time.perf_counter() - t0:.1f}s", flush=True)
    return pd.concat([feat, extra], axis=1)
