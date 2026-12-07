"""In-race online adaptation using the model's own residuals on laps already published.

For target row i (prediction time t_i) in race r, the 'live residual set' is
{y_j - pred_j : j in race r, label_available_at_j <= t_i}, restricted to the latest W
published laps (any driver), optionally the same driver only. Everything is causal.
  * bias: pred_i + lam * median(live residuals)            (point correction)
  * scale: interval half-widths scaled by mad_live / mad_cal (interval adaptation)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import v4lib as L


def live_stats(pred: pd.DataFrame, feat: pd.DataFrame, window: int = 40, min_n: int = 10,
               same_driver: bool = False) -> pd.DataFrame:
    df = pred.merge(feat[["row_id", "driver_number", "prediction_time", "label_available_at"]],
                    on="row_id", validate="one_to_one")
    df["resid"] = df.target_lap_time - df.prediction
    med = np.full(len(df), np.nan)
    mad = np.full(len(df), np.nan)
    cnt = np.zeros(len(df))
    df = df.reset_index(drop=True)
    for _, idx in df.groupby("session_key").indices.items():
        s = df.iloc[idx]
        avail = L._secs(s.label_available_at)
        order = np.argsort(avail, kind="stable")
        a, r, d = avail[order], s.resid.to_numpy()[order], s.driver_number.to_numpy()[order]
        cut = L._secs(s.prediction_time)
        hi = np.searchsorted(a, cut, side="right")
        dr = s.driver_number.to_numpy()
        for k, row in enumerate(idx):
            if same_driver:
                sel = r[:hi[k]][d[:hi[k]] == dr[k]][-window:]
            else:
                sel = r[max(0, hi[k] - window):hi[k]]
            cnt[row] = len(sel)
            if len(sel) >= min_n:
                med[row] = np.median(sel)
                mad[row] = np.median(np.abs(sel - np.median(sel)))
    df["live_median"], df["live_mad"], df["live_n"] = med, mad, cnt
    return df
