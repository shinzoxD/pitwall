"""Rebuild a finished race as a live-timing recording (same line format as `python -m fastf1.livetiming save`)
from the F1 static archive, so the live FastF1 path (live_fastf1_convert.py, live_runner --fastf1) can be
tested end to end on any past race. Each message gets the absolute time t0 + stream offset.

Runs in work/fastf1-venv:  python v4/make_pseudo_recording.py <year> <event> <out.txt>
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fastf1_adapter as A  # noqa: E402

TOPICS = {"session_info": "SessionInfo", "driver_list": "DriverList", "session_status": "SessionStatus",
          "lap_count": "LapCount", "track_status": "TrackStatus", "timing_data": "TimingData",
          "timing_app_data": "TimingAppData", "race_control_messages": "RaceControlMessages",
          "weather_data": "WeatherData", "heartbeat": "Heartbeat", "extrapolated_clock": "ExtrapolatedClock"}


def main(year: int, event: str, out: Path):
    import fastf1
    from fastf1 import _api
    fastf1.set_log_level("ERROR")
    fastf1.Cache.enable_cache(str(A.CACHE))
    s = fastf1.get_session(year, event, "R")
    t0 = A.heartbeat_t0(s.api_path) - A.HEARTBEAT_LAG
    msgs = []
    for page, topic in TOPICS.items():
        try:
            entries = _api.fetch_page(s.api_path, page)
        except Exception as e:  # noqa: BLE001
            print("skip", page, e)
            continue
        if not entries:
            continue
        if isinstance(entries, dict):  # plain json page (not a stream): put it at t0
            msgs.append((t0, topic, entries))
            continue
        for off, content in entries:
            msgs.append((t0 + pd.Timedelta(_api.to_timedelta(off)), topic, content))
    msgs.sort(key=lambda m: m[0])
    with open(out, "w", encoding="utf-8") as f:
        for ts, topic, content in msgs:
            f.write(str([topic, content, ts.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"]) + "\n")
    print(f"{len(msgs)} messages, {msgs[0][0]} .. {msgs[-1][0]} -> {out}")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
