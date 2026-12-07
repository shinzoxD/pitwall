"""F1 live-timing recording (FastF1 SignalR client, `python -m fastf1.livetiming save`) -> OpenF1-shaped raw
endpoints for the UNCHANGED V3 parser, plus one in-progress row per running car (the lap to forecast).

Runs in work/fastf1-venv. Used by live_runner.py --fastf1 (live, or replay of a recording with --until).

    fastf1-venv\\Scripts\\python.exe v4/live_fastf1_convert.py <recording.txt> <year> <event> <out_dir> [--until ISO-UTC]

Only messages stamped at or before --until (default: everything in the file) are used, so a replay sees
exactly what the live feed had published by then.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fastf1_adapter as A  # noqa: E402

TS = re.compile(r"'(\d{4}-\d\d-\d\dT[\d:.]+Z?)'\]\s*$")


def truncate(src: Path, until: pd.Timestamp | None) -> Path:
    """Copy complete lines (and, with `until`, only those stamped <= until) to a temp file."""
    fd, name = tempfile.mkstemp(suffix=".txt", prefix="ff_live_")
    import os
    os.close(fd)
    out = Path(name)
    initial = []  # the recorder's initial-state lines: no timestamp, content as a JSON string
    with open(src, encoding="utf-8", errors="replace") as f, open(out, "w", encoding="utf-8") as g:
        for line in f:
            if not line.endswith("\n"):  # line still being written by the recorder
                break
            m = TS.search(line)
            if m is None:
                if line.rstrip().endswith("'']"):
                    try:
                        cat, content, _ = ast.literal_eval(line.strip())
                        initial.append((cat, json.loads(content) if isinstance(content, str) else content))
                    except (ValueError, SyntaxError):
                        pass
                continue
            if until is not None and pd.Timestamp(m.group(1)).tz_localize(None) > until:
                break
            if initial:  # stamp the initial state with the first real timestamp
                for cat, content in initial:
                    g.write(str([cat, content, m.group(1)]) + "\n")
                initial = []
            g.write(line)
    return out


def live_timing_data(path: str):
    """FastF1 LiveTimingData whose session start = first 'Started' SessionStatus message (works for live
    recordings and for make_pseudo_recording.py files, which carry no SessionData.StatusSeries)."""
    from fastf1.livetiming.data import LiveTimingData

    class LTD(LiveTimingData):
        def _try_set_correct_start_date(self, data):
            for elem in data:
                if elem.startswith("['SessionStatus'") and "'Status': 'Started'" in elem:
                    m = TS.search(elem)
                    if m:
                        self._start_date = pd.Timestamp(m.group(1)).tz_localize(None).to_pydatetime()
                        return
            try:
                super()._try_set_correct_start_date(data)
            except (KeyError, TypeError):
                pass

    return LTD(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("year", type=int)
    ap.add_argument("event")
    ap.add_argument("out_dir")
    ap.add_argument("--until")
    a = ap.parse_args()
    import fastf1
    fastf1.set_log_level("ERROR")
    fastf1.Cache.set_disabled()
    t_start = time.time()
    until = None if a.until is None else pd.Timestamp(a.until).tz_convert("UTC").tz_localize(None)
    f = truncate(Path(a.recording), until)
    try:
        ltd = live_timing_data(str(f))
        ltd.load()
        s = fastf1.get_session(a.year, a.event, "R")
        s.load(laps=True, telemetry=False, weather=True, messages=True, livedata=ltd)
        t0 = pd.Timestamp(ltd._start_date)
        t0 = t0.tz_convert("UTC").tz_localize(None) if t0.tzinfo else t0
        key = a.year * 1000 + int(s.event.RoundNumber)
        raw, session = A.convert_session(s, key, a.year, t0, livedata=ltd)
    finally:
        f.unlink(missing_ok=True)
    now = until if until is not None else pd.Timestamp.now("UTC").tz_localize(None)
    finished = any(m["category"] == "Flag" and m["flag"] == "CHEQUERED" for m in raw["race_control"])
    laps = pd.DataFrame(raw["laps"])
    added = 0
    if len(laps) and not finished:
        laps["start"] = pd.to_datetime(laps.date_start, utc=True).dt.tz_localize(None)
        med = laps.lap_duration.median()
        for d, g in laps.groupby("driver_number"):
            last = g.loc[g.lap_number.idxmax()]
            if pd.isna(last.lap_duration):
                continue  # FastF1 already has the lap in progress
            nxt = last.start + pd.Timedelta(seconds=float(last.lap_duration))
            if (now - nxt).total_seconds() > 2.5 * med or nxt > now:  # stopped / retired car, or not started
                continue
            raw["laps"].append({"session_key": key, "meeting_key": key, "driver_number": int(d),
                                "lap_number": int(last.lap_number) + 1, "lap_duration": None,
                                "date_start": A._iso(nxt), "is_pit_out_lap": any(
                                    p["driver_number"] == int(d) and p["lap_number"] == int(last.lap_number)
                                    for p in raw["pit"]),
                                "duration_sector_1": None, "duration_sector_2": None, "duration_sector_3": None,
                                "i1_speed": None, "i2_speed": None, "st_speed": None})
            st = [x for x in raw["stints"] if x["driver_number"] == int(d)]
            if st:
                st = max(st, key=lambda x: x["stint_number"])
                st["lap_end"] = max(st["lap_end"], int(last.lap_number) + 1)
            added += 1
    session["fastf1_live"] = {"until_utc": None if until is None else until.isoformat() + "Z", "t0_utc": t0.isoformat() + "Z",
                              "in_progress_rows": added, "finished": finished, "convert_seconds": round(time.time() - t_start, 1)}
    A.write_raw(Path(a.out_dir), session, raw)
    print(json.dumps(session["fastf1_live"] | {"key": key, "laps": len(raw["laps"])}), flush=True)


if __name__ == "__main__":
    main()
