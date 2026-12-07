"""Simulate a live race for testing live_runner --fastf1 in LIVE mode (wall clock, growing file).

Takes a recording (make_pseudo_recording.py), shifts every timestamp so that `start_min` minutes after
the race start is NOW, writes everything up to now at once, then appends the rest in real time for
`minutes` minutes (like the FastF1 recorder does).

    python v4/sim_live_feed.py <recording.txt> <out.txt> <start_min> <minutes>
"""
import re
import sys
import time

import pandas as pd

src, out, start_min, minutes = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
TS = re.compile(r"'(\d{4}-\d\d-\d\dT[\d:.]+Z?)'\]\s*$")
lines = open(src, encoding="utf-8").read().splitlines()
started = next(l for l in lines if l.startswith("['SessionStatus', {'Status': 'Started'"))
t_start = pd.Timestamp(TS.search(started).group(1)).tz_localize(None)
shift = pd.Timestamp.now("UTC").tz_localize(None) - (t_start + pd.Timedelta(minutes=start_min))
ANY = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)(Z|\+00:00)?")


def move(match):  # every timestamp in the line, incl. 'Utc' fields inside messages (race control etc.)
    t = pd.Timestamp(match.group(1)) + shift
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + (match.group(2) or "")


shifted = []
for l in lines:
    m = TS.search(l)
    if not m:
        continue
    t = pd.Timestamp(m.group(1)).tz_localize(None) + shift
    shifted.append((t, ANY.sub(move, l)))
stop = pd.Timestamp.now("UTC").tz_localize(None) + pd.Timedelta(minutes=minutes)
with open(out, "w", encoding="utf-8") as f:
    i = 0
    while i < len(shifted):
        now = pd.Timestamp.now("UTC").tz_localize(None)
        if now > stop:
            break
        while i < len(shifted) and shifted[i][0] <= now:
            f.write(shifted[i][1] + "\n")
            i += 1
        f.flush()
        time.sleep(0.5)
print("fed", i, "of", len(shifted), "lines; shift", shift)
