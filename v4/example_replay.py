"""Replay a real race up to a moment and print what the production model forecasts.

    python v4/example_replay.py [session_key] [fraction_of_race] [model_dir] [stint_dir]

Defaults: 2026 Interlagos (11412), 45% through the race, v4/models/v9e3 (next lap + stint).
Everything published after the chosen moment is hidden; laps in progress are 'current'.
(Note: production models were trained on this race, so this demonstrates the API, not accuracy.)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictor as P  # noqa: E402
import v4lib as L  # noqa: E402

key = int(sys.argv[1]) if len(sys.argv) > 1 else 11412
frac = float(sys.argv[2]) if len(sys.argv) > 2 else 0.45
model_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).parent / "models" / "v9e3"
stint_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else model_dir / "stint"
raw = pd.concat([pd.read_parquet(L.ORIGINAL), pd.read_parquet(L.EXTERNAL)])
race = raw.loc[raw.session_key.eq(key)].copy()
start = pd.to_datetime(race.date_start, utc=True)
avail = pd.to_datetime(race.available_at, utc=True)
T = start.min() + (start.max() - start.min()) * frac
published, in_progress = avail <= T, (start <= T) & (avail > T)
cur = race.loc[in_progress].sort_values("lap_number").groupby("driver_number").head(1).index
hide = ["lap_duration", "lap_end_time", "available_at", "is_pit_in_lap", "is_neutralized", "is_clean_target",
        "is_valid_duration", "is_control_release_uncertain_lap"]
live = pd.concat([race.loc[published], race.loc[cur].assign(**{c: np.nan for c in hide})])
for c in ["is_pit_in_lap", "is_neutralized", "is_clean_target"]:
    live[c] = live[c].astype("boolean")

model = P.V4Predictor.load(model_dir / "next_lap")
nxt = model.predict(live)
actual = race.set_index(race.session_key.astype(str) + ":" + race.driver_number.astype(str) + ":"
                        + race.lap_number.astype(str)).lap_duration
nxt["actual"] = nxt.row_id.map(actual)
print(f"{race.circuit_short_name.iloc[0]} {race.year.iloc[0]} at {T:%H:%M:%S} UTC - next-lap forecasts")
print(nxt[["driver_number", "lap_number", "compound", "tyre_age", "prediction", "lower80", "upper80", "actual"]]
      .round(3).to_string(index=False))
stint = model.predict_stint(live, stint_dir, laps_ahead=10)
wide = stint.pivot(index="driver_number", columns="h", values="prediction").round(2)
wide = wide.loc[sorted(wide.index, key=int)]
print("\nStint forecast on current tyres (seconds per lap, 1..10 laps ahead):")
print(wide.to_string())

