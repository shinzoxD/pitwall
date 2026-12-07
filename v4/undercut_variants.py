"""Undercut backtest variants (same 270 pairs as strategy.py). All inputs causal at A's in-lap start
except the stop laps themselves (scenario inputs: 'if A pits at p and B at q')."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import strategy as S  # noqa: E402

raw = S.load_raw()
wf = pd.read_parquet(HERE / "dev_v5" / "fresh_tyre_walkforward.parquet")
rows = pd.read_parquet(HERE / "dev_v5" / "fresh_tyre_rows.parquet")
st = rows.drop_duplicates(["session_key", "driver_number", "stop_lap"]).set_index(
    ["session_key", "driver_number", "stop_lap"])
ub = pd.read_parquet(HERE / "dev_v5" / "undercut_backtest.parquet")
jm = wf.set_index(["session_key", "driver_number", "stop_lap", "j"]).pred_jmed
md = wf.set_index(["session_key", "driver_number", "stop_lap", "j"]).pred_model
# B's most recent clean lap known at A's in-lap start, relative to B's pre-stop pace reference
raw = raw.sort_values(["session_key", "driver_number", "lap_number"])
from pitwall_bench.forecast import _clean  # noqa: E402


def last_clean_before(sk, d, t):
    g = raw.loc[(raw.session_key == sk) & (raw.driver_number == d) & (raw.avail <= t)]
    g = g.loc[[_clean(r) for r in g.to_dict("records")]]
    return (float(g.lap_duration.iloc[-1]), float(g.lap_duration.tail(5).median())) if len(g) >= 3 else (np.nan, np.nan)


out = []
for r in ub.itertuples():
    a = st.loc[(r.session_key, r.a, r.p)]
    n = r.q + 2 - r.p
    t0 = a.in_start
    b_last, b_med = last_clean_before(r.session_key, r.b, t0)
    a_last, a_med = last_clean_before(r.session_key, r.a, t0)
    a_new_j = sum(jm.get((r.session_key, r.a, r.p, j), 0.0) for j in range(2, r.q + 2 - r.p))
    a_new_m = sum(md.get((r.session_key, r.a, r.p, j), 0.0) for j in range(2, r.q + 2 - r.p))
    old_laps = r.q - r.p  # B's laps on old tyres before its in-lap
    b_deg = (b_last - b_med) if np.isfinite(b_last) else 0.0
    out.append({**r._asdict(),
                "jmed": r.naive + a_new_j,
                "model": r.naive + a_new_m,
                "jmed_bdeg": r.naive + a_new_j - b_deg * old_laps,
                "jmed_bdeg_half": r.naive + a_new_j - 0.5 * b_deg * old_laps})
o = pd.DataFrame(out)
for c in ["hold", "naive", "model", "jmed", "jmed_bdeg", "jmed_bdeg_half"]:
    e = (o.gap_after - o[c]).abs()
    print(f"{c:15s} gap MAE {e.mean():.3f}  median {e.median():.3f}  call right {((o.gap_after > 0) == (o[c] > 0)).mean():.3f}"
          f"  2026 call {((o.gap_after > 0) == (o[c] > 0))[o.session_key > 11000].mean():.3f}")
print("pairs 2026:", int((o.session_key > 11000).sum()))
o.to_parquet(HERE / "dev_v5" / "undercut_variants.parquet", index=False)
