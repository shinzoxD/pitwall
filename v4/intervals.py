"""Walk-forward (sequential) split-conformal prediction intervals for V4 point forecasts.

For race r, residuals y - prediction from races strictly before r are the calibration set.
Mondrian variant: residual quantiles are taken within bins of a lap-start difficulty score
(prior_clean_std_5 and |interval| based), with bin edges fixed from calibration data only.
Asymmetric: separate lower/upper quantiles of signed residuals (laps are right-skewed).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVELS = {"80": (0.10, 0.90), "90": (0.05, 0.95)}


def difficulty(frame: pd.DataFrame) -> np.ndarray:
    std = frame["prior_clean_std_5"].to_numpy(float)
    gap = np.abs(pd.to_numeric(frame["interval"], errors="coerce").to_numpy(float))
    traffic = np.where(np.isfinite(gap) & (gap < 1.5), 1.0, 0.0)
    return np.nan_to_num(std, nan=np.nanmedian(std)) + 0.3 * traffic


def sequential_intervals(pred: pd.DataFrame, feat: pd.DataFrame, race_order: list, n_bins: int = 4,
                         min_cal: int = 2000, window_races: int | None = None) -> pd.DataFrame:
    """pred: row_id, session_key, target_lap_time, prediction. feat: row_id + difficulty inputs."""
    df = pred.merge(feat[["row_id", "prior_clean_std_5", "interval"]], on="row_id", validate="one_to_one")
    df["score"] = difficulty(df)
    df["resid"] = df.target_lap_time - df.prediction
    out = []
    for i, race in enumerate(race_order):
        cur = df.loc[df.session_key.eq(race)].copy()
        prev_races = race_order[:i] if window_races is None else race_order[max(0, i - window_races):i]
        cal = df.loc[df.session_key.isin(prev_races)]
        if len(cal) < min_cal or cur.empty:
            continue
        edges = np.quantile(cal.score, np.linspace(0, 1, n_bins + 1)[1:-1])
        cal_bin, cur_bin = np.searchsorted(edges, cal.score), np.searchsorted(edges, cur.score)
        for name, (lo, hi) in LEVELS.items():
            qlo = np.array([np.quantile(cal.resid[cal_bin == b], lo) for b in range(n_bins)])
            qhi = np.array([np.quantile(cal.resid[cal_bin == b], hi) for b in range(n_bins)])
            cur[f"lower{name}"] = cur.prediction + qlo[cur_bin]
            cur[f"upper{name}"] = cur.prediction + qhi[cur_bin]
        out.append(cur)
    return pd.concat(out, ignore_index=True)


def interval_report(iv: pd.DataFrame) -> dict:
    rep = {}
    for name in LEVELS:
        inside = (iv.target_lap_time >= iv[f"lower{name}"]) & (iv.target_lap_time <= iv[f"upper{name}"])
        width = iv[f"upper{name}"] - iv[f"lower{name}"]
        per_race = inside.groupby(iv.session_key).mean()
        rep[name] = {"coverage": float(inside.mean()), "mean_width_s": float(width.mean()),
                     "median_width_s": float(width.median()),
                     "worst_race_coverage": float(per_race.min()), "best_race_coverage": float(per_race.max())}
    return rep
