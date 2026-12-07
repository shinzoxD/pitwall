"""V4 direct multi-lap stint forecasts (h = 1..10 laps ahead on the current tyres).

Origin = lap-start feature row of lap n (all information known at its start).
Target(h) = duration of lap n+h-1 by the same driver, if that lap is an eligible clean
lap in the SAME stint. Intermediate laps need not be clean (they are simply not targets).
Projected-state features at the target lap: tyre age + h - 1, lap number + h - 1.
One model is trained across horizons with h as a feature. Anchor = origin's median-of-5.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import v4b
import v4lib as L

H = 10
HORIZON_EXTRA = ["h", "tyre_age_at_target", "lap_at_target", "stint_lap_at_target"]


def horizon_rows(feat: pd.DataFrame, raw: pd.DataFrame, max_h: int = H) -> pd.DataFrame:
    raw = raw.copy()
    raw["row_id"] = (raw.session_key.astype(str) + ":" + raw.driver_number.astype(str) + ":"
                     + raw.lap_number.astype(str))
    stint = raw.set_index("row_id").stint_number
    f = feat.copy()
    f["stint_number"] = f.row_id.map(stint)
    f["lap_number"] = pd.to_numeric(f.lap_number)
    targets = f.loc[f.target_eligible, ["session_key", "driver_number", "lap_number", "stint_number",
                                         "target_lap_time", "label_available_at"]]
    key = targets.set_index(["session_key", "driver_number", "lap_number"])
    parts = []
    for h in range(1, max_h + 1):
        o = f.copy()
        o["h"] = h
        o["target_lap"] = o.lap_number + h - 1
        idx = pd.MultiIndex.from_arrays([o.session_key, o.driver_number, o.target_lap])
        hit = key.reindex(idx)
        o["target_h"] = hit.target_lap_time.to_numpy()
        o["target_stint"] = hit.stint_number.to_numpy()
        o["target_available_at"] = hit.label_available_at.to_numpy()
        o = o.loc[o.target_h.notna() & (o.target_stint == o.stint_number)]
        parts.append(o)
    out = pd.concat(parts, ignore_index=True)
    out["tyre_age_at_target"] = out.tyre_age + out.h - 1
    out["lap_at_target"] = out.lap_number + out.h - 1
    out["stint_lap_at_target"] = out.stint_lap + out.h - 1
    out["hid"] = out.row_id + "@" + out.h.astype(str)
    return out


def fit_predict_h(train: pd.DataFrame, test: pd.DataFrame, cfg: dict, seed: int) -> np.ndarray:
    from catboost import CatBoostRegressor
    numeric, cats = L.feature_lists(cfg)
    cols = numeric + HORIZON_EXTRA + cats
    model = CatBoostRegressor(iterations=cfg.get("iterations", 600), depth=cfg.get("depth", 6),
                              learning_rate=cfg.get("learning_rate", .05), loss_function="MAE",
                              l2_leaf_reg=cfg.get("l2", 10.), random_seed=seed, task_type="GPU", devices="0",
                              border_count=128, max_ctr_complexity=1, verbose=False, allow_writing_files=False)
    y = train.target_h.to_numpy(float) - L.base_values(train, cfg)
    model.fit(train[cols], y, cat_features=cats)
    return L.base_values(test, cfg) + model.predict(test[cols])


def walk_forward_h(rows: pd.DataFrame, races: list, cfg: dict, refit_every: int = 3, seed: int = 17):
    """Train rows must have their TARGET published before the test race starts."""
    preds = []
    for i in range(0, len(races), refit_every):
        block = races[i:i + refit_every]
        start = rows.loc[rows.session_key.isin(block), "session_date"].min()
        tr = rows.loc[rows.session_date < start]
        te = rows.loc[rows.session_key.isin(block)]
        t = time.perf_counter()
        p = fit_predict_h(tr, te, cfg, seed)
        out = te[["hid", "row_id", "session_key", "h", "target_h", "prior_clean_last",
                  "prior_clean_median_5", "prior_stint_slope"]].copy()
        out["prediction"] = p
        preds.append(out)
        print(f"block {i // refit_every}: train {len(tr)} test {len(te)} {time.perf_counter() - t:.0f}s", flush=True)
    return pd.concat(preds, ignore_index=True)
