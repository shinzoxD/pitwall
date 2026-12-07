"""Development walk-forward over the last 29 original races (2023-2025 data only).

Usage: python v4/dev_run.py <config_name> [<config_name> ...]
       python v4/dev_run.py --setup   (build features, references, frozen V3 native preds)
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

HERE = Path(__file__).resolve().parent
DEV = HERE / "dev"
N_DEV = 29

CONFIGS = {
    # V3 feature set and recipe, but retrained before each race (isolates the walk-forward effect)
    "v3feat_wf": {"v4_features": False, "driver_id": True, "iterations": 450},
    "v4_drv": {"v4_features": True, "driver_id": True, "iterations": 450},
    "v4": {"v4_features": True, "driver_id": False, "iterations": 450},
    # first "v4" run had all-empty field features (datetime-unit bug); this is its formal equivalent
    "v4_nofield": {"v4_features": True, "driver_id": False, "iterations": 450, "field": False},
    "v4_hl365": {"v4_features": True, "driver_id": False, "iterations": 450, "half_life_days": 365},
    "v4_hl180": {"v4_features": True, "driver_id": False, "iterations": 450, "half_life_days": 180},
    "v4_it900": {"v4_features": True, "driver_id": False, "iterations": 900},
    "v4_it250": {"v4_features": True, "driver_id": False, "iterations": 250},
    "v4_d8": {"v4_features": True, "driver_id": False, "iterations": 450, "depth": 8},
    "v4_rmse": {"v4_features": True, "driver_id": False, "iterations": 450, "loss": "RMSE"},
    "v4_huber": {"v4_features": True, "driver_id": False, "iterations": 450, "loss": "Huber:delta=0.6"},
}


def load_dev():
    feat = L.build_v4(L.ORIGINAL, "original")
    elig = feat.loc[feat.target_eligible].copy()
    order = L.race_order(feat)
    dev_races = order[-N_DEV:]
    targets = [(r, elig.loc[elig.session_key.eq(r)]) for r in dev_races]
    return elig, targets


def setup():
    DEV.mkdir(exist_ok=True)
    elig, targets = load_dev()
    dev = pd.concat([f for _, f in targets], ignore_index=True)
    base = dev[["row_id", "session_key", "target_lap_time"]].copy()
    for name, fn in L.REFERENCES.items():
        base[name] = fn(dev)
    from catboost import CatBoostRegressor
    from pitwall_bench.forecast import FEATURES
    m = CatBoostRegressor()
    m.load_model(str(L.ROOT / "artifacts/boosting/quality-v3-depth6-mae-s17/point_model.cbm"))
    base["v3_native_frozen"] = dev.prior_clean_median_5.to_numpy(float) + m.predict(dev[FEATURES])
    base.to_parquet(DEV / "references.parquet", index=False)
    # 2026: only confirm the eligible target identity matches the V3 external evaluation.
    ext = L.build_v4(L.EXTERNAL, "external2026")
    ids = set(ext.loc[ext.target_eligible, "row_id"])
    saved = set(pd.read_parquet(L.ROOT / "artifacts/final/quality-v3/external2026/predictions.parquet",
                                columns=["row_id"]).row_id)
    print(json.dumps({"dev_races": len(targets), "dev_targets": len(dev),
                      "ext_eligible": len(ids), "ext_saved": len(saved), "ext_identical": ids == saved}))
    rep = {k: L.metrics(base.target_lap_time, base[k]) for k in [*L.REFERENCES, "v3_native_frozen"]}
    print(pd.DataFrame(rep).T.round(4).to_string())


def run(name: str, seeds=(17,)):
    tag = name if len(seeds) == 1 else f"{name}_s{len(seeds)}"
    if (DEV / f"{tag}.parquet").exists():
        print(tag, "already done; skipping", flush=True)
        return
    elig, targets = load_dev()
    cfg = CONFIGS[name]
    t = time.perf_counter()
    pred = L.walk_forward(elig, targets, cfg, seeds=seeds, refit_every=cfg.get("refit_every", 1))
    pred.to_parquet(DEV / f"{tag}.parquet", index=False)
    ref = pd.read_parquet(DEV / "references.parquet")
    df = ref.merge(pred[["row_id", "prediction"]], on="row_id", validate="one_to_one")
    m = L.metrics(df.target_lap_time, df.prediction)
    m["vs_median5_ci"] = L.race_bootstrap(df, "prediction", "median5", n=2000)
    m["seconds"] = round(time.perf_counter() - t, 1)
    print(tag, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()}), flush=True)
    with open(DEV / "results.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"config": tag, **cfg, **m}) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "--setup":
        setup()
    else:
        seeds = (17,)
        args = sys.argv[1:]
        if args[0].startswith("--seeds="):
            seeds = tuple(int(s) for s in args[0].split("=")[1].split(","))
            args = args[1:]
        for n in args:
            run(n, seeds)
