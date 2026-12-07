"""V9 causality: recompute race-control features for random rows using ONLY messages timed at or
before that row's lap start; values must equal the full-session computation. Plus coverage."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v9  # noqa: E402

feat = pd.concat([v9.build_v9(L.ORIGINAL, "original"), v9.build_v9(L.EXTERNAL, "external2026")], ignore_index=True)
rc = v9.race_control(feat.session_key.unique())
rng = np.random.default_rng(0)
sample = feat.loc[feat.target_eligible].sample(400, random_state=1)
bad = 0
for _, r in sample.iterrows():
    cut = float(L._secs(pd.Series([r.prediction_time]))[0])
    msgs = [m for m in rc.get(int(r.session_key), []) if m.get("date") and
            float(v9._t([m["date"]])[0]) <= cut]
    f = v9.session_rc_features(msgs, np.array([float(r.driver_number)]), np.array([cut]))
    for k in v9.RC_FEATURES:
        a, b = f[k][0], r[k]
        if not ((np.isnan(a) and np.isnan(b)) or np.isclose(a, b)):
            bad += 1
            print("MISMATCH", r.row_id, k, a, b)
print("checked", len(sample) * len(v9.RC_FEATURES), "values, mismatches", bad)
e = feat.loc[feat.target_eligible]
print("sessions with race control:", len(rc), "of", feat.session_key.nunique())
print(e.assign(y26=e.session_key > 11000).groupby("y26")[v9.RC_FEATURES].agg(lambda s: s.notna().mean()).round(3).to_string())
print(e[v9.RC_FEATURES].describe().T.round(2).to_string())
