"""V5 development: walk-forward over the last 29 original races + all 20 reserved-2026 races.

Allowed only AFTER the one-shot V4 2026 evaluation (v4/final/receipt.json) exists; from then
on 2026 is development data and the next untouched test is the late-2026 races.
Usage: python v4/dev_v5.py <config> [...]  |  --setup
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4b  # noqa: E402
import v4lib as L  # noqa: E402
import v5  # noqa: E402

HERE = Path(__file__).resolve().parent
DEV = HERE / "dev_v5"
if not (HERE / "final" / "receipt.json").exists():
    raise SystemExit("V5 development needs the completed one-shot V4 2026 receipt first")

A, T, E = v4b.AHEAD_FEATURES, v5.TREND_FEATURES, v5.ERA_FEATURES
TEL = ["st_last_vs_med5", "i1_last_vs_med5", "i2_last_vs_med5", "s1_last_vs_med5", "s2_last_vs_med5",
       "s3_last_vs_med5", "st_med5_vs_field", "st_last_vs_prev"]
ROAD = ["ahead_st_delta", "behind_st_delta", "ahead_s1_last_vs_med5"]
FRESH = ["stint_clean_n", "stint_last_vs_anchor", "field_pit_gain", "field_pit_gain_n"]
RC = ["blue_n_120", "blue_n_race", "since_blue", "field_blue_60", "since_caution_end", "drs_on"]
BASE = {"v4_features": True, "driver_id": False, "iterations": 450, "base": "last"}
CONFIGS = {
    "ctrl": {**BASE, "extra_numeric": A},
    "trend": {**BASE, "extra_numeric": A + T},
    "era": {**BASE, "extra_numeric": A + E},
    "hl120": {**BASE, "extra_numeric": A, "half_life_days": 120},
    "hl365": {**BASE, "extra_numeric": A, "half_life_days": 365},
    "trend_era": {**BASE, "extra_numeric": A + T + E},
    "v4frozen_1seed": {**BASE, "extra_numeric": A, "iterations": 1400, "learning_rate": .025},
    "trend_ratio": {**BASE, "extra_numeric": A + T, "ratio": True},
    "trend_it1400": {**BASE, "extra_numeric": A + T, "iterations": 1400, "learning_rate": .025},
    "trend_l2_3": {**BASE, "extra_numeric": A + T, "l2": 3.0},
    "trend_l2_30": {**BASE, "extra_numeric": A + T, "l2": 30.0},
    "trend_drv": {**BASE, "extra_numeric": A + T, "driver_id": True},
    "trend_l2_1": {**BASE, "extra_numeric": A + T, "l2": 1.0},
    "tel": {**BASE, "extra_numeric": A + T + TEL, "l2": 3.0},
    "tel_it1400": {**BASE, "extra_numeric": A + T + TEL, "l2": 3.0, "iterations": 1400, "learning_rate": .025},
    "road": {**BASE, "extra_numeric": A + T + TEL + ROAD, "l2": 3.0},
    "road_it1400": {**BASE, "extra_numeric": A + T + TEL + ROAD, "l2": 3.0, "iterations": 1400, "learning_rate": .025},
    "fresh": {**BASE, "extra_numeric": A + T + TEL + FRESH, "l2": 3.0},
    "fresh_it1400": {**BASE, "extra_numeric": A + T + TEL + FRESH, "l2": 3.0, "iterations": 1400, "learning_rate": .025},
    "tel_lr015_it2500": {**BASE, "extra_numeric": A + T + TEL, "l2": 3.0, "iterations": 2500, "learning_rate": .015},
    "trend_ratio_pct": {**BASE, "extra_numeric": A + T, "ratio": True, "ratio_scale": 100.0, "l2": 3.0},
    "trend_l2_3_it1400": {**BASE, "extra_numeric": A + T, "l2": 3.0, "iterations": 1400, "learning_rate": .025},
    # V9 (2026-11-19 midday): race-control features
    "rc": {**BASE, "extra_numeric": A + T + TEL + FRESH + RC, "l2": 3.0},
    "rc_it1400": {**BASE, "extra_numeric": A + T + TEL + FRESH + RC, "l2": 3.0, "iterations": 1400, "learning_rate": .025},
}
_V8E3 = json.loads((HERE / "frozen_recipe_v8e3.json").read_text(encoding="utf-8"))["config"]
CONFIGS["v8e3_full"] = _V8E3  # same pipeline as below, without race-control features (control)
CONFIGS["v9e3"] = {**_V8E3, "extra_numeric": _V8E3["extra_numeric"] + RC}


def load():
    import v9  # superset of V5-V8 columns (adds race-control features)
    o = v9.build_v9(L.ORIGINAL, "original")
    x = v9.build_v9(L.EXTERNAL, "external2026")
    feat = v5.add_era_counter(pd.concat([o, x], ignore_index=True))
    elig = feat.loc[feat.target_eligible].copy()
    races = L.race_order(o)[-29:] + L.race_order(x)
    return elig, [(r, elig.loc[elig.session_key.eq(r)]) for r in races if elig.session_key.eq(r).any()]


def run(name, seeds=(17,)):
    DEV.mkdir(exist_ok=True)
    if (DEV / f"{name}.parquet").exists():
        print(name, "done already", flush=True)
        return
    elig, targets = load()
    t = time.perf_counter()
    pred = L.walk_forward(elig, targets, CONFIGS[name], seeds=seeds)
    pred.to_parquet(DEV / f"{name}.parquet", index=False)
    is26 = pred.session_key.isin(set(elig.loc[elig.season >= 2026, "session_key"]))
    m = {"all": L.metrics(pred.target_lap_time, pred.prediction)["mae"],
         "orig29": L.metrics(pred.target_lap_time[~is26], pred.prediction[~is26])["mae"],
         "y2026": L.metrics(pred.target_lap_time[is26], pred.prediction[is26])["mae"],
         "seconds": round(time.perf_counter() - t, 1)}
    print(name, json.dumps({k: round(v, 5) for k, v in m.items()}), flush=True)
    with open(DEV / "results.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"config": name, **m}) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "--setup":
        elig, targets = load()
        print("targets", len(elig.loc[elig.session_key.isin([r for r, _ in targets])]), "races", len(targets))
        print(elig[T + E].describe().T.round(3).to_string())
    else:
        for n in sys.argv[1:]:
            run(n)
