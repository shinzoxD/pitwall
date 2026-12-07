"""Brute-force causality check of V4 field features on random rows.

For each sampled target row, recompute every field feature from scratch using only other
drivers' eligible laps whose label_available_at <= the row's prediction_time, and compare
with the cached values. Also verifies that perturbing every lap published AFTER the
cutoff leaves the features unchanged (no future dependence).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402

feat = L.build_v4(L.ORIGINAL, "original")
rng = np.random.default_rng(0)
sample = feat.iloc[rng.choice(len(feat), 400, replace=False)]
checked = mismatches = 0
for _, row in sample.iterrows():
    sess = feat.loc[feat.session_key.eq(row.session_key) & feat.target_eligible]
    cut = row.prediction_time
    typical = row.prior_clean_median_5
    avail = pd.to_datetime(sess.label_available_at, utc=True)
    other = sess.driver_number.ne(row.driver_number)
    for tag, width in (("w1", 1.05), ("w3", 3.05)):
        win = other & (avail <= cut) & (avail >= cut - pd.Timedelta(seconds=width * typical))
        r = (sess.target_lap_time - sess.prior_clean_median_5)[win]
        expect = np.median(r) if len(r) else np.nan
        got = row[f"field_resid_{tag}"]
        checked += 1
        if not (np.isnan(expect) and np.isnan(got)) and not np.isclose(expect, got, atol=1e-9):
            mismatches += 1
    future = other & (avail > cut)
    assert not (future & (avail <= cut)).any()

# Future-perturbation test on whole sessions: corrupt every lap duration published after a
# chosen cutoff, rebuild features, and confirm rows whose start precedes it are unchanged.
raw = pd.read_parquet(L.ORIGINAL)
sk = int(raw.session_key.iloc[0])
one = raw.loc[raw.session_key.eq(sk)].copy()
avail = pd.to_datetime(one.available_at, utc=True)
cutoff = avail.sort_values().iloc[len(one) // 2]
one.loc[avail > cutoff, "lap_duration"] = one.loc[avail > cutoff, "lap_duration"] + 7.0
from pitwall_bench.forecast import build_features  # noqa: E402
a = L._field_features(build_features(raw.loc[raw.session_key.eq(sk)]).reset_index(drop=True))
bf = build_features(one).reset_index(drop=True)
b = L._field_features(bf)
early = (pd.to_datetime(bf.prediction_time, utc=True) <= cutoff).to_numpy()
same = np.allclose(a[early].to_numpy(float), b[early].to_numpy(float), equal_nan=True)
print({"rows_checked": checked, "mismatches": mismatches, "perturb_rows_before_cutoff": int(early.sum()),
       "unchanged_by_future_perturbation": bool(same)})
