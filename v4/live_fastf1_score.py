"""Score FastF1-path live forecasts (live_runner --fastf1 --save-forecasts) against the OpenF1 archive's
clean laps, and compare with the OpenF1-path replay (replay_tol_check.py ... <out.parquet>) on the same laps.

    python v4/live_fastf1_score.py <fastf1_forecasts.parquet> <openf1_session_key> [openf1_replay.parquet]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402

ff_path, key = Path(sys.argv[1]), int(sys.argv[2])
truth = pd.concat([pd.read_parquet(p) for p in [L.ORIGINAL, L.EXTERNAL,
                   L.ROOT / "artifacts/datasets/season-2026-late-v3/laps.parquet"]], ignore_index=True)
truth = truth.loc[truth.session_key.eq(key)]
truth = truth.assign(dl=truth.driver_number.astype(int).astype(str) + ":" + truth.lap_number.astype(int).astype(str)).set_index("dl")


def first_per_lap(h: pd.DataFrame) -> pd.DataFrame:
    h = h.copy()
    parts = h.row_id.str.split(":")
    h["dl"] = parts.str[1] + ":" + parts.str[2]
    if "made_at" in h:
        h = h.sort_values("made_at")
    h = h.drop_duplicates("dl", keep="first").set_index("dl")
    h["actual"] = truth.lap_duration.reindex(h.index)
    h["clean"] = truth.is_clean_target.astype("boolean").reindex(h.index)
    return h.loc[h.clean.fillna(False) & h.actual.notna()]


def show(name, h):
    e = (h.actual - h.prediction).abs()
    hit = ((h.actual >= h.lower80) & (h.actual <= h.upper80)).mean()
    print(f"{name}: {len(h)} clean laps, MAE {e.mean():.4f}, 80% hit {hit:.3f}")


ff = first_per_lap(pd.read_parquet(ff_path))
show("FastF1 path (all its laps)", ff)
if len(sys.argv) > 3:
    of = pd.read_parquet(sys.argv[3])
    of = first_per_lap(of.loc[of.cutoff_tol.eq(1.0)].rename(columns={"index": "row_id"}) if "row_id" not in of else
                       of.loc[of.cutoff_tol.eq(1.0)])
    common = ff.index.intersection(of.index)
    show("FastF1 path, common laps", ff.loc[common])
    show("OpenF1 path, common laps", of.loc[common])
    d = (ff.loc[common].prediction - of.loc[common].prediction).abs()
    print(f"|forecast difference| between paths: median {d.median():.3f} s, p90 {d.quantile(.9):.3f}, max {d.max():.3f}")
    print(f"laps only FastF1: {len(ff.index.difference(of.index))}, only OpenF1: {len(of.index.difference(ff.index))}")
