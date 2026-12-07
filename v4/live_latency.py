"""How long after a car crosses the line does its lap time appear in the LIVE F1 timing feed?

Recording: FastF1 live client file (message timestamps = feed emission time). For each car, the message in
which TimingData NumberOfLaps becomes n is the publication of lap n. Line crossing = OpenF1 lap n end
(date_start + lap_duration). Prints the distribution of publication - crossing; Task B assumes <= 1 s.

    python v4/live_latency.py <recording.txt> <openf1 laps.json>
"""
import ast
import json
import re
import sys

import numpy as np
import pandas as pd

rec, laps_json = sys.argv[1], sys.argv[2]
TS = re.compile(r"'(\d{4}-\d\d-\d\dT[\d:.]+Z?)'\]\s*$")
pub = {}
with open(rec, encoding="utf-8", errors="replace") as f:
    for line in f:
        if not line.startswith("['TimingData'"):
            continue
        m = TS.search(line)
        if not m:
            continue
        try:
            _, content, ts = ast.literal_eval(line.strip())
        except (ValueError, SyntaxError):
            continue
        for drv, v in (content.get("Lines") or {}).items():
            if isinstance(v, dict) and "NumberOfLaps" in v:
                key = (int(drv), int(v["NumberOfLaps"]))
                pub.setdefault(key, pd.Timestamp(ts).tz_localize(None) if pd.Timestamp(ts).tzinfo is None
                               else pd.Timestamp(ts).tz_convert("UTC").tz_localize(None))
laps = pd.DataFrame(json.load(open(laps_json, encoding="utf-8")))
laps = laps.loc[laps.lap_duration.notna() & laps.date_start.notna()]
laps["end"] = (pd.to_datetime(laps.date_start, utc=True, format="mixed")
               + pd.to_timedelta(laps.lap_duration, unit="s")).dt.tz_localize(None)
rows = []
for r in laps.itertuples():
    p = pub.get((int(r.driver_number), int(r.lap_number)))
    if p is not None:
        rows.append((p - r.end).total_seconds())
d = np.array(rows)
first = min(pub.values())
d = d[np.isfinite(d)]
print(f"{len(d)} laps published after the recorder started ({first}); publication - line crossing, s:")
for q in [0.05, 0.25, 0.5, 0.75, 0.95, 0.99]:
    print(f"  p{int(q * 100):02d} {np.quantile(d, q):+.3f}")
print(f"  share <= 1.0 s: {(d <= 1.0).mean():.3f}; <= 0.5 s: {(d <= 0.5).mean():.3f}; max {d.max():+.3f}")
