"""Is the previous target lap's time really known at the next lap's prediction time (protocol timing)?"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v10  # noqa: E402

f = pd.concat([v10.build_v10(L.ORIGINAL, "original"), v10.build_v10(L.EXTERNAL, "external2026")], ignore_index=True)
f = f.loc[f.target_eligible].sort_values(["session_key", "driver_number", "lap_number"])
g = f.groupby(["session_key", "driver_number"])
f["prev_lap"] = g.lap_number.shift(1)
f["prev_target"] = g.target_lap_time.shift(1)
f["prev_label_at"] = g.label_available_at.shift(1)
c = f.loc[f.lap_number - f.prev_lap == 1].copy()
print("rows with previous lap a target:", len(c))
print("prediction_time dtype", c.prediction_time.dtype, "label_available_at", c.prev_label_at.dtype)
pt = L._secs(c.prediction_time)
la = L._secs(c.prev_label_at)
print("prev label_available_at - prediction_time (s): ", pd.Series(la - pt).describe().round(3).to_string())
print("share prev label available <= prediction time:", round(float(np.mean(la <= pt + 1e-6)), 4))
print("prior_clean_last == prev target:", round(float(np.mean(np.isclose(c.prior_clean_last, c.prev_target))), 4))
print(c[["session_key", "driver_number", "lap_number", "prior_clean_last", "prev_target", "prior_lap_time"]].head(8))
print("available_at - prediction_time:", pd.Series(L._secs(c.available_at) - pt).describe().round(3).to_string())
