"""Live race runner: every few seconds, take what has been published so far, forecast the next lap
for every car (with 80% ranges), and write a snapshot JSON (+ print a table).

Feeds:
  --replay <session_key> [--speed 20]   replay an archived race as if live (clock runs `speed` x
                                        real time; only data published before the replay clock is used)
  --openf1 <session_key>                poll the OpenF1 REST API. Live sessions need a paid OpenF1
                                        account; put the access token in env OPENF1_TOKEN. Without a
                                        token this works only for finished (historical) sessions.
  --fastf1 <recording> --year Y --event E   F1's own live timing via a FastF1 recording (F1 TV account)
Options: --every <seconds of race time between forecasts, default 30>, --out <snapshot.json>,
         --model <dir> (default models/v11_live: Task B timing + 2018-2022 history + VSC fix),
         --cutoff-tol <s> (default: the timing the model was trained for; 1.0 for v11_live, 0 for V9E3).

    python v4/live_runner.py --replay 11420 --speed 60 --every 60
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parser_shim  # noqa: E402
import predictor as P  # noqa: E402
import strategy as S  # noqa: E402
import strategy_tool as ST  # noqa: E402
import v4lib as L  # noqa: E402
sys.path.insert(0, str(L.ROOT / "src"))
from pitwall_bench import data  # noqa: E402


def with_sector_columns(frame: pd.DataFrame, raw_laps: list[dict]) -> pd.DataFrame:
    """Attach the laps endpoint's sector times / speed traps (V6 features) to the normalised frame; without
    them v6 looks them up in the local archive, which has no rows for a live race."""
    import v6
    cols = v6.SPEEDS + v6.SECTORS
    if not raw_laps:
        return frame.assign(**{c: np.nan for c in cols})
    v = pd.DataFrame(raw_laps)
    v = v.reindex(columns=["driver_number", "lap_number", *cols])
    v["driver_number"] = pd.to_numeric(v.driver_number).astype(int)
    v["lap_number"] = pd.to_numeric(v.lap_number).astype(int)
    for c in cols:
        v[c] = pd.to_numeric(v[c], errors="coerce")
    v = v.drop_duplicates(["driver_number", "lap_number"], keep="last")
    out = frame.drop(columns=[c for c in cols if c in frame.columns])
    out = out.assign(driver_number=pd.to_numeric(out.driver_number).astype(int),
                     lap_number=pd.to_numeric(out.lap_number).astype(int))
    return out.merge(v, on=["driver_number", "lap_number"], how="left")


class ReplayFeed:
    def __init__(self, key: int, speed: float):
        raw = S.load_raw()
        self.race = raw.loc[raw.session_key.eq(key)].drop(columns=["avail"]).copy()
        start = pd.to_datetime(self.race.date_start, utc=True)
        self.t0, self.t1 = start.min(), start.max()
        self.speed = speed
        self.wall0 = time.monotonic()
        self.rc = None
        for base in __import__("v6").RAW_DIRS:
            f = base / "2026" / str(key) / "race_control.json"
            if not f.exists():
                f = next(iter(base.glob(f"*/{key}/race_control.json")), None) if base.exists() else None
            if f and f.exists():
                self.rc = parser_shim.fix_messages(json.loads(f.read_text(encoding="utf-8")))
                break

    def now(self):
        return self.t0 + pd.Timedelta(seconds=(time.monotonic() - self.wall0) * self.speed)

    def snapshot(self, T):
        live, _ = ST.freeze(self.race, (T - self.t0) / (self.t1 - self.t0)) if T < self.t1 else ST.freeze(self.race, 1.0)
        msgs = [m for m in (self.rc or []) if pd.Timestamp(m["date"]) <= T]
        return live, msgs

    def done(self, T):
        return T > self.t1


class OpenF1Feed:
    """Polls OpenF1 and normalises with the unchanged V3 parser. Token (paid live access) from OPENF1_TOKEN."""

    def __init__(self, key: int):
        self.key = key
        self.token = os.environ.get("OPENF1_TOKEN")
        self.tmp = HERE / "live_cache" / str(key)

    def _get(self, ep):
        url = f"https://api.openf1.org/v1/{ep}?" + urllib.parse.urlencode({"session_key": self.key})
        h = {"User-Agent": "research-archive-client/0.1", "Accept": "application/json"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
            return json.loads(r.read())

    def now(self):
        return pd.Timestamp.now(tz="UTC")

    def snapshot(self, T):
        sess = self._get("sessions")[0]
        raw = {ep: self._get(ep) for ep in data.ENDPOINTS}
        raw = parser_shim.fix_raw(raw)  # 2026 "VSC ENDING" wording (see parser_shim.py)
        frame = with_sector_columns(data.normalize_session(sess, raw), raw.get("laps", []))
        # laps whose duration is not yet published are the laps in progress
        for c in ["is_pit_in_lap", "is_neutralized", "is_clean_target"]:
            frame[c] = frame[c].astype("boolean")
        cur = frame.loc[frame.lap_duration.isna()].sort_values("lap_number").groupby("driver_number").head(1).index
        live = pd.concat([frame.loc[frame.lap_duration.notna()], frame.loc[cur]])
        return live, raw.get("race_control", [])

    def done(self, T):
        return False


class FastF1Feed:
    """F1 live timing via a FastF1 recording (`python -m fastf1.livetiming save <file>` running in
    work/fastf1-venv with a signed-in F1 TV account). Each snapshot converts the recording with
    live_fastf1_convert.py (fastf1-venv) and normalises it with the unchanged V3 parser.
    With replay=True the clock steps through the recording deterministically (every `step` s)."""

    PY = L.ROOT.parents[1] / "work" / "fastf1-venv" / "Scripts" / "python.exe"

    def __init__(self, recording: str, year: int, event: str, replay: bool, step: float):
        import re
        self.rec, self.year, self.event, self.replay, self.step = Path(recording), year, event, replay, step
        self.out = HERE / "live_cache" / f"fastf1_{year}_{event.replace(' ', '_')}"
        self.finished = False
        self.T = None
        if replay:
            text = self.rec.read_text(encoding="utf-8", errors="replace")
            stamps = re.findall(r"'(\d{4}-\d\d-\d\dT[\d:.]+Z?)'\]", text)
            started = re.search(r"\['SessionStatus', \{'Status': 'Started'[^\n]*'(\d{4}-\d\d-\d\dT[\d:.]+Z?)'\]", text)
            utc = lambda s: pd.Timestamp(s).tz_convert("UTC") if pd.Timestamp(s).tzinfo else pd.Timestamp(s, tz="UTC")  # noqa: E731
            self.t_end = utc(stamps[-1])
            self.T = utc(started.group(1) if started else stamps[0]) + pd.Timedelta(seconds=step)
        self.key = None

    def now(self):
        if self.replay:
            return self.T
        return pd.Timestamp.now(tz="UTC")

    def snapshot(self, T):
        import subprocess
        cmd = [str(self.PY), str(HERE / "live_fastf1_convert.py"), str(self.rec), str(self.year), self.event, str(self.out)]
        if self.replay:
            cmd += ["--until", T.isoformat()]
            self.T = T + pd.Timedelta(seconds=self.step)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("convert failed:", (r.stderr or "")[-400:], flush=True)
            return pd.DataFrame(columns=["lap_duration"]), []
        sess = json.loads((self.out / "session.json").read_text(encoding="utf-8"))
        raw = parser_shim.fix_raw({ep: json.loads((self.out / f"{ep}.json").read_text(encoding="utf-8"))
                                   for ep in data.ENDPOINTS})
        self.key = sess["session_key"]
        self.finished = bool(sess.get("fastf1_live", {}).get("finished"))
        frame = with_sector_columns(data.normalize_session(sess, raw), raw["laps"])
        for c in ["is_pit_in_lap", "is_neutralized", "is_clean_target"]:
            frame[c] = frame[c].astype("boolean")
        cur = frame.loc[frame.lap_duration.isna()].sort_values("lap_number").groupby("driver_number").head(1).index
        live = pd.concat([frame.loc[frame.lap_duration.notna()], frame.loc[cur]])
        return live, [m for m in raw["race_control"] if m.get("date") and pd.Timestamp(m["date"]) <= T]

    def done(self, T):
        return (self.replay and T > self.t_end) or self.finished


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=int)
    ap.add_argument("--openf1", type=int)
    ap.add_argument("--speed", type=float, default=20.0)
    ap.add_argument("--every", type=float, default=30.0)
    ap.add_argument("--max-steps", type=int, default=10 ** 6)
    ap.add_argument("--out", default=str(HERE / "live_snapshot.json"))
    ap.add_argument("--model", default=str(HERE / "models" / "v11_live"),
                    help="production default since 2026-12-05: v11_live (models/v9e3 = previous default)")
    ap.add_argument("--cutoff-tol", type=float, default=None,
                    help="seconds after lap start for lap-feed data; default = what the model was trained for")
    ap.add_argument("--fastf1", help="FastF1 live-timing recording file (growing during a live race)")
    ap.add_argument("--year", type=int)
    ap.add_argument("--event", help="event name for FastF1, e.g. 'Abu Dhabi'")
    ap.add_argument("--fastf1-replay", action="store_true", help="step through a finished recording instead of live")
    ap.add_argument("--save-forecasts", help="parquet path: every forecast with the time it was made")
    ap.add_argument("--replay-from", help="FastF1 replay: start the clock at this UTC time instead of the race start")
    a = ap.parse_args()
    if a.fastf1:
        feed = FastF1Feed(a.fastf1, a.year, a.event, a.fastf1_replay, a.every)
        if a.fastf1_replay and a.replay_from:
            feed.T = pd.Timestamp(a.replay_from).tz_convert("UTC")
        if a.fastf1_replay:
            a.speed = 1e9  # deterministic stepping: no waiting
    else:
        feed = ReplayFeed(a.replay, a.speed) if a.replay else OpenF1Feed(a.openf1)
    key = a.replay or a.openf1
    model = P.V4Predictor.load(Path(a.model) / "next_lap")
    hist = []
    for step in range(a.max_steps):
        T = feed.now()
        if feed.done(T):
            break
        live, msgs = feed.snapshot(T)
        key = getattr(feed, "key", None) or key
        pace = a.speed if (a.replay or a.fastf1_replay) else 1
        cur = live.loc[live.lap_duration.isna()]
        if cur.empty:
            time.sleep(a.every / pace)
            continue
        try:
            fc = model.predict(live, race_control={key: msgs}, cutoff_tol=a.cutoff_tol)
        except ValueError as e:  # e.g. first laps: no car has three clean laps yet
            print(f"[{T:%H:%M:%S}] no forecasts yet ({e})", flush=True)
            time.sleep(a.every / pace)
            continue
        hist.append(fc.assign(made_at=T.isoformat(), made_at_wall=pd.Timestamp.now(tz="UTC").isoformat()))
        if a.save_forecasts:
            pd.concat(hist, ignore_index=True).to_parquet(a.save_forecasts, index=False)
        snap = {"session_key": key, "clock_utc": T.isoformat(), "messages": len(msgs),
                "forecasts": fc[["driver_number", "lap_number", "compound", "tyre_age", "prediction",
                                 "lower80", "upper80"]].round(3).to_dict("records")}
        Path(a.out).write_text(json.dumps(snap, indent=1, default=float), encoding="utf-8")
        print(f"[{T:%H:%M:%S}] {len(fc)} forecasts; e.g. " + ", ".join(
            f"#{int(r.driver_number)} L{int(r.lap_number)} {r.prediction:.2f}s" for r in fc.head(3).itertuples()), flush=True)
        time.sleep(a.every / pace)
    if a.replay and hist:  # replay: score the live forecasts against what happened
        h = pd.concat(hist).drop_duplicates("row_id", keep="first")
        act = feed.race.set_index(feed.race.session_key.astype(str) + ":" + feed.race.driver_number.astype(str)
                                  + ":" + feed.race.lap_number.astype(str))
        h["actual"] = h.row_id.map(act.lap_duration)
        h["clean"] = h.row_id.map(act.is_clean_target.astype("boolean"))
        ok = h.loc[h.clean.fillna(False) & h.actual.notna()]
        print(f"replay scored: {len(ok)} clean laps, MAE {np.abs(ok.actual - ok.prediction).mean():.3f} s, "
              f"80% range hit {((ok.actual >= ok.lower80) & (ok.actual <= ok.upper80)).mean():.3f}")


if __name__ == "__main__":
    main()
