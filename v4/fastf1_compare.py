"""Compare a FastF1-converted race (fastf1_adapter.py) with the same race from OpenF1, both run through the
UNCHANGED V3 parser. Matches rows on (driver, lap) and reports agreement of the fields the model uses.

    python v4/fastf1_compare.py 2023001 [openf1_session_key]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
sys.path.insert(0, str(L.ROOT / "src"))
from pitwall_bench import data  # noqa: E402

FF = L.ROOT / "artifacts/datasets/fastf1-v11/raw"


def load_ff(key: int | str) -> pd.DataFrame:
    d = Path(key) if not str(key).isdigit() else FF / str(int(key) // 1000) / str(key)
    sess = json.loads((d / "session.json").read_text(encoding="utf-8"))
    raw = {ep: json.loads((d / f"{ep}.json").read_text(encoding="utf-8")) for ep in data.ENDPOINTS}
    return data.normalize_session(sess, raw)


def main(key: int, of_key: int | None):
    ff = load_ff(key)
    allr = pd.concat([pd.read_parquet(L.ORIGINAL), pd.read_parquet(L.EXTERNAL),
                      pd.read_parquet(L.ROOT / "artifacts/datasets/season-2026-late-v3/laps.parquet")], ignore_index=True)
    if of_key is None:  # same race = same calendar day
        day = pd.to_datetime(ff.date_start, utc=True).min().date()
        cand = allr.loc[pd.to_datetime(allr.date_start, utc=True).dt.date.eq(day), "session_key"].unique()
        of_key = int(cand[0])
    of = allr.loc[allr.session_key.eq(of_key)]
    m = ff.merge(of, on=["driver_number", "lap_number"], suffixes=("_ff", "_of"))
    print(f"FastF1 {key}: {len(ff)} rows; OpenF1 {of_key}: {len(of)} rows; matched {len(m)}")
    dd = (m.lap_duration_ff - m.lap_duration_of).abs()
    print(f"lap_duration both present: {int((m.lap_duration_ff.notna() & m.lap_duration_of.notna()).sum())}, "
          f"|diff|>0.001 s: {int((dd > 0.001).sum())}, ff-only: {int((m.lap_duration_ff.notna() & m.lap_duration_of.isna()).sum())}, "
          f"of-only: {int((m.lap_duration_ff.isna() & m.lap_duration_of.notna()).sum())}")
    ds = (pd.to_datetime(m.date_start_ff, utc=True) - pd.to_datetime(m.date_start_of, utc=True)).dt.total_seconds()
    print("date_start diff (ff - of) s: median %.3f, p05 %.3f, p95 %.3f, |diff|>1 s: %d" % (
        ds.median(), ds.quantile(.05), ds.quantile(.95), int((ds.abs() > 1).sum())))
    for c in ["is_clean_target", "is_pit_in_lap", "is_pit_out_lap", "is_neutralized", "compound", "tyre_age"]:
        if f"{c}_ff" in m:
            a, b = m[f"{c}_ff"], m[f"{c}_of"]
            same = (a.astype(str) == b.astype(str))
            print(f"{c}: agree {same.mean():.4f} ({int((~same).sum())} differ)")
    both = m.loc[m.is_clean_target_ff.fillna(False).astype(bool) & m.is_clean_target_of.fillna(False).astype(bool)]
    print(f"clean in both: {len(both)}; clean ff only {int((m.is_clean_target_ff.fillna(False).astype(bool) & ~m.is_clean_target_of.fillna(False).astype(bool)).sum())}; "
          f"clean of only {int((~m.is_clean_target_ff.fillna(False).astype(bool) & m.is_clean_target_of.fillna(False).astype(bool)).sum())}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
