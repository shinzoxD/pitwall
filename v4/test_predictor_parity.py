"""Live-truncation parity: features built from a race cut at time T (future hidden, laps in
progress marked current with no duration/flags) must equal the batch features."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictor as P  # noqa: E402
import v4b  # noqa: E402
import v4lib as L  # noqa: E402

raw_all = pd.read_parquet(L.ORIGINAL)
import v5  # noqa: E402
import v6  # noqa: E402
import v8  # noqa: E402
import v9  # noqa: E402
batch = v9.build_v9(L.ORIGINAL, "original").set_index("row_id")
cols = (L.V4_NUMERIC + v4b.AHEAD_FEATURES + v5.TREND_FEATURES + v6.TELEMETRY_FEATURES + v8.V8_FEATURES
        + v9.RC_FEATURES)
RC_ALL = v9.race_control(raw_all.session_key.unique())
TARGET_FLAGS = ["lap_duration", "lap_end_time", "available_at", "is_pit_in_lap", "is_neutralized",
                "is_clean_target", "is_valid_duration", "is_control_release_uncertain_lap"]
rng = np.random.default_rng(1)
checked = bad = 0
for sk in rng.choice(raw_all.session_key.unique(), 6, replace=False):
    race = raw_all.loc[raw_all.session_key.eq(sk)].copy()
    start = pd.to_datetime(race.date_start, utc=True)
    avail = pd.to_datetime(race.available_at, utc=True)
    for frac in (0.35, 0.7):
        T = start.min() + (start.max() - start.min()) * frac
        published = avail <= T
        in_progress = (start <= T) & ~published
        # each driver's earliest unpublished lap that has started is its current lap
        cur = race.loc[in_progress].sort_values("lap_number").groupby("driver_number").head(1).index
        live = pd.concat([race.loc[published], race.loc[cur].assign(**{c: np.nan for c in TARGET_FLAGS})])
        for c in ["is_pit_in_lap", "is_neutralized", "is_clean_target"]:
            live[c] = live[c].astype("boolean")
        try:
            tsec = float(L._secs(pd.Series([T]))[0])
            rc_live = {int(sk): [m for m in RC_ALL.get(int(sk), []) if m.get("date")
                                 and float(v9._t([m["date"]])[0]) <= tsec]}  # messages received so far
            feat = P.features_from_raw(live, rc_live).set_index("row_id")
        except ValueError as error:
            print("SKIP", sk, frac, "published", int(published.sum()), "current", len(cur),
                  "clean_published", int(race.loc[published, "is_clean_target"].fillna(False).astype(bool).sum()), error)
            continue
        ids = race.loc[cur].apply(lambda r: f"{r.session_key}:{r.driver_number}:{r.lap_number}", axis=1)
        ids = [i for i in ids if i in feat.index and i in batch.index]
        a = feat.loc[ids, cols].to_numpy(float)
        b = batch.loc[ids, cols].to_numpy(float)
        ok = np.isclose(a, b, equal_nan=True, atol=1e-9)
        checked += len(ids)
        if not ok.all():
            bad += int((~ok.all(axis=1)).sum())
            badcols = [cols[j] for j in np.where(~ok.all(axis=0))[0]]
            print("MISMATCH", sk, frac, badcols)
print({"rows_checked": checked, "rows_mismatched": bad})
