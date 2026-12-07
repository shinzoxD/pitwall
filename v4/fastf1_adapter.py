"""FastF1 -> OpenF1-shaped raw endpoints, so the UNCHANGED V3 parser (pitwall_bench.data.normalize_session)
labels every lap exactly as for the OpenF1 races (clean-lap rules, caution intervals, lap-start joins).

Runs in the separate FastF1 environment (work/fastf1-venv) so the main environment is never changed.

    fastf1-venv\\Scripts\\python.exe v4/fastf1_adapter.py <year> [<round> ...]   # default: all rounds
    fastf1-venv\\Scripts\\python.exe v4/fastf1_adapter.py validate 2023 1        # compare with OpenF1

Writes artifacts/datasets/fastf1-v11/raw/<year>/<session_key>/{session,laps,stints,pit,weather,intervals,
race_control}.json. session_key = year * 1000 + round (no collision with OpenF1 keys < 100000).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/datasets/fastf1-v11"
CACHE = ROOT.parents[1] / "work" / "fastf1-cache"
warnings.filterwarnings("ignore")


def _iso(ts) -> str | None:
    if ts is None or pd.isna(ts):
        return None
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    # one fixed format (always 6 fractional digits): pandas infers the datetime unit per column from the
    # strings, and the unchanged V3 parser's as-of joins fail on mixed ns/us columns
    return ts.round("us").strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def _num(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
        return None
    if isinstance(v, pd.Timedelta):
        return v.total_seconds()
    return float(v)


def _gap(v):
    """FastF1 timing-stream gap strings ('+1.234', '1 L', 'LAP 12', '') -> float seconds or None."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().lstrip("+")
    try:
        return float(s)
    except ValueError:
        return None


def heartbeat_t0(api_path: str) -> pd.Timestamp:
    """UTC of session time 0 without loading telemetry: median of (Heartbeat Utc - stream offset).
    (FastF1 only sets t0_date when car/position data are loaded.)"""
    from fastf1 import _api
    hb = _api.fetch_page(api_path, "heartbeat")
    d = [pd.Timestamp(c["Utc"]).tz_convert("UTC").tz_localize(None) - pd.Timedelta(_api.to_timedelta(off))
         for off, c in hb if isinstance(c, dict) and "Utc" in c]
    return pd.Series(d).median().round("ms")


# Heartbeat Utc runs ~2 s ahead of the telemetry clock in the static archive (2023 Bahrain: 2.072 s;
# with the correction FastF1 lap starts are within 0.15 s of OpenF1's). Checked on more races in RUN_LOG.
HEARTBEAT_LAG = pd.Timedelta(seconds=2.07)


def convert(year: int, rnd: int) -> dict:
    import fastf1
    CACHE.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(CACHE))
    fastf1.set_log_level("ERROR")
    s = fastf1.get_session(year, rnd, "R")
    s.load(laps=True, telemetry=False, weather=True, messages=True)
    key = year * 1000 + rnd
    try:
        t0 = heartbeat_t0(s.api_path) - HEARTBEAT_LAG
    except Exception:  # noqa: BLE001
        t0 = None
    sched = pd.Timestamp(s.date)
    if t0 is None or pd.isna(t0) or abs((t0 - sched).total_seconds()) > 24 * 3600:
        # broken heartbeat (e.g. 2018): FastF1's own t0 from position/car data (slow but exact)
        s.load(laps=True, telemetry=True, weather=True, messages=True)
        t0 = pd.Timestamp(s.t0_date)
        print(f"{year} {rnd}: heartbeat t0 unusable, telemetry t0 {t0}", flush=True)
    raw, session = convert_session(s, key, year, t0)
    d = OUT / "raw" / str(year) / str(key)
    write_raw(d, session, raw)
    return {"key": key, "event": str(s.event.get("EventName")), "laps": len(raw["laps"]), "rc": len(raw["race_control"]),
            "intervals": len(raw["intervals"])}


def write_raw(d: Path, session: dict, raw: dict):
    d.mkdir(parents=True, exist_ok=True)
    (d / "session.json").write_text(json.dumps(session), encoding="utf-8")
    for ep, v in raw.items():
        (d / f"{ep}.json").write_text(json.dumps(v), encoding="utf-8")


def convert_session(s, key: int, year: int, t0: pd.Timestamp, livedata=None) -> tuple[dict, dict]:
    """Loaded FastF1 race session -> (OpenF1-shaped raw endpoints, session dict). t0 = UTC of session time 0."""
    import fastf1
    from fastf1 import api
    ev = s.event
    laps = s.laps.copy()
    laps["LapStartDate"] = t0 + laps.LapStartTime
    session = {"session_key": key, "meeting_key": key, "year": year, "session_name": "Race",
               "country_name": str(ev.get("Country")), "circuit_short_name": str(ev.get("Location")),
               "circuit_key": None, "date_start": _iso(laps.LapStartDate.min() if len(laps) else t0),
               "date_end": _iso(t0 + laps.Time.max()) if len(laps) else None, "source": "fastf1 " + fastf1.__version__}
    rows, raw_laps = [], []
    for r in laps.itertuples():
        d = int(r.DriverNumber)
        rows.append({"session_key": key, "meeting_key": key, "driver_number": d, "lap_number": int(r.LapNumber),
                     "lap_duration": _num(r.LapTime), "date_start": _iso(r.LapStartDate),
                     "is_pit_out_lap": bool(pd.notna(r.PitOutTime)),
                     "duration_sector_1": _num(r.Sector1Time), "duration_sector_2": _num(r.Sector2Time),
                     "duration_sector_3": _num(r.Sector3Time), "i1_speed": _num(r.SpeedI1),
                     "i2_speed": _num(r.SpeedI2), "st_speed": _num(r.SpeedST)})
    stints = []
    for (drv, st), g in laps.groupby(["DriverNumber", "Stint"]):
        g = g.sort_values("LapNumber")
        first = g.iloc[0]
        age = _num(first.TyreLife)
        stints.append({"session_key": key, "driver_number": int(drv), "stint_number": int(st),
                       "lap_start": int(first.LapNumber), "lap_end": int(g.LapNumber.max()),
                       "compound": str(first.Compound).upper() if pd.notna(first.Compound) else None,
                       "tyre_age_at_start": None if age is None else max(age - 1.0, 0.0)})
    pit = [{"session_key": key, "driver_number": int(r.DriverNumber), "lap_number": int(r.LapNumber),
            "date": _iso(t0 + r.PitInTime)} for r in laps.itertuples() if pd.notna(r.PitInTime)]
    w = s.weather_data
    weather = [{"date": _iso(t0 + r.Time), "air_temperature": _num(r.AirTemp), "track_temperature": _num(r.TrackTemp),
                "humidity": _num(r.Humidity), "rainfall": int(bool(r.Rainfall)), "wind_speed": _num(r.WindSpeed),
                "wind_direction": _num(r.WindDirection), "pressure": _num(r.Pressure)} for r in w.itertuples()]
    _, stream = api.timing_data(s.api_path, livedata=livedata)
    intervals = [{"date": _iso(t0 + r.Time), "driver_number": int(r.Driver), "gap_to_leader": _gap(r.GapToLeader),
                  "interval": _gap(r.IntervalToPositionAhead)} for r in stream.itertuples() if pd.notna(r.Time)]
    rc = []
    for r in s.race_control_messages.itertuples():
        rc.append({"date": _iso(r.Time), "category": str(r.Category), "message": str(r.Message),
                   "flag": None if pd.isna(r.Flag) else str(r.Flag), "scope": None if pd.isna(r.Scope) else str(r.Scope),
                   "sector": None if pd.isna(r.Sector) else int(r.Sector),
                   "driver_number": None if pd.isna(r.RacingNumber) else int(r.RacingNumber),
                   "lap_number": None if pd.isna(r.Lap) else int(r.Lap), "session_key": key})
    # OpenF1 merges the session-status stream into race_control (category SessionStatus)
    status_text = {"Started": "SESSION STARTED", "Finished": "SESSION FINISHED", "Aborted": "SESSION ABORTED",
                   "Ends": "SESSION ENDED"}
    for r in s.session_status.itertuples():
        if r.Status in status_text:
            rc.append({"date": _iso(t0 + r.Time), "category": "SessionStatus", "message": status_text[r.Status],
                       "flag": None, "scope": None, "sector": None, "driver_number": None, "lap_number": None,
                       "session_key": key})
    rc.sort(key=lambda m: m["date"] or "")
    raw = {"laps": rows, "stints": stints, "pit": pit, "weather": weather, "intervals": intervals, "race_control": rc}
    return raw, session


if __name__ == "__main__":
    if sys.argv[1] == "validate":
        print(convert(int(sys.argv[2]), int(sys.argv[3])))
    else:
        import fastf1
        year = int(sys.argv[1])
        rounds = [int(a) for a in sys.argv[2:]] or list(fastf1.get_event_schedule(year, include_testing=False).RoundNumber)
        for rnd in rounds:
            d = OUT / "raw" / str(year) / str(year * 1000 + rnd)
            if (d / "race_control.json").exists():
                continue
            try:
                print(json.dumps(convert(year, rnd)), flush=True)
            except Exception as e:  # noqa: BLE001
                print(json.dumps({"year": year, "round": rnd, "error": f"{type(e).__name__}: {e}"}), flush=True)
