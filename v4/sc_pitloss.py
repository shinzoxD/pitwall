"""Pit loss under a safety car / VSC, relative to cars that stayed out on the same laps.

loss_rel = (in-lap + out-lap of the stopping car) - (median over non-stopping cars of their
           durations on the same two lap numbers).  Writes dev_v5/sc_pit_stops.parquet.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import strategy as S  # noqa: E402
from pitwall_bench.forecast import _bool  # noqa: E402

raw = S.load_raw()
out = []
for sk, race in raw.groupby("session_key"):
    pit_in = race.is_pit_in_lap.astype("boolean").fillna(False)
    pit_out = race.is_pit_out_lap.astype("boolean").fillna(False)
    neut = race.is_neutralized.astype("boolean").fillna(False)
    lap_dur = race.set_index(["driver_number", "lap_number"]).lap_duration
    stoppers = race.loc[pit_in, ["driver_number", "lap_number"]]
    for r in race.loc[pit_in & neut].itertuples():
        nxt = (r.driver_number, r.lap_number + 1)
        if nxt not in lap_dur.index or pd.isna(lap_dur[nxt]) or pd.isna(r.lap_duration):
            continue
        busy = set(stoppers.loc[stoppers.lap_number.between(r.lap_number - 1, r.lap_number + 1), "driver_number"])
        others = []
        for d in race.driver_number.unique():
            if d in busy or d == r.driver_number:
                continue
            a, b = lap_dur.get((d, r.lap_number)), lap_dur.get((d, r.lap_number + 1))
            if a is not None and b is not None and pd.notna(a) and pd.notna(b):
                others.append(a + b)
        if len(others) >= 5:
            out.append({"session_key": int(sk), "driver_number": int(r.driver_number), "lap_number": int(r.lap_number),
                        "circuit": r.circuit_short_name, "session_date": r.session_date,
                        "loss_rel": float(r.lap_duration + lap_dur[nxt] - np.median(others))})
df = pd.DataFrame(out)
df.to_parquet(HERE / "dev_v5" / "sc_pit_stops.parquet", index=False)
print("neutralized stops:", len(df), "median relative loss %.2f s, IQR %.2f-%.2f" %
      (df.loss_rel.median(), df.loss_rel.quantile(.25), df.loss_rel.quantile(.75)))
g = pd.read_csv(HERE / "pit_loss_by_circuit.csv").set_index("circuit").median_loss
df["green"] = df.circuit.map(g)
print("ratio to circuit green loss: median %.2f" % (df.loss_rel / df.green).median())
