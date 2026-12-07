"""Download OpenF1 car_data (speed, throttle, brake, gear, rpm, drs; ~3.7 Hz) for V10 development.

Only races already in the development set (70 original + 20 reserved 2026 + Las Vegas 2026 preview)
are fetched. Qatar / Abu Dhabi 2026 are never fetched here (they are the untouched V10 test).
One request per (session, driver), 2 s pacing, generic User-Agent, compact parquet per driver.

    python v4/fetch_car_data.py            # resumable; skips files already present
    python v4/fetch_car_data.py --probe    # one request, print size/time
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402

OUT = L.ROOT / "artifacts/datasets/car_data-v10"
BLOCKED = {11428, 11436}  # Qatar, Abu Dhabi 2026: test races for V10, never fetched for development
COLS = ["date", "speed", "throttle", "brake", "n_gear", "rpm", "drs"]
_last = [0.0]


def get(url: str, tries: int = 6):
    for k in range(tries):
        wait = 2.0 - (time.monotonic() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-archive-client/0.1",
                                                       "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            body = e.read()
            if e.code == 404 and b"No results" in body:
                return b"[]"
            wait = min(120, 10 * 2 ** k) if e.code == 429 else 5 * (k + 1)
            print(f"  HTTP {e.code} after {time.monotonic() - _last[0]:.0f}s on try {k + 1}; "
                  f"retry-after={e.headers.get('Retry-After')}; waiting {wait}s; {body[:120]!r}", flush=True)
            time.sleep(wait)
        except Exception as e:  # noqa: BLE001
            print(f"  {type(e).__name__} after {time.monotonic() - _last[0]:.0f}s on try {k + 1}: {e}", flush=True)
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"failed: {url}")


WINDOWS = {}


def pairs():
    frames = [pd.read_parquet(p, columns=["session_key", "driver_number", "date_start"])
              for p in [L.ORIGINAL, L.EXTERNAL, HERE / "preview/11420/laps.parquet"] if p.exists()]
    d = pd.concat(frames)
    d["date_start"] = pd.to_datetime(d.date_start, utc=True, errors="coerce")
    for sk, g in d.groupby("session_key"):
        WINDOWS[int(sk)] = (g.date_start.min() - pd.Timedelta(minutes=2), g.date_start.max() + pd.Timedelta(minutes=5))
    d = d[["session_key", "driver_number"]].drop_duplicates()
    d = d.loc[~d.session_key.astype(int).isin(BLOCKED)]
    return sorted((int(s), int(n)) for s, n in zip(d.session_key, d.driver_number))


def fetch_one(sk: int, drv: int) -> dict:
    path = OUT / str(sk) / f"{drv}.parquet"
    if path.exists():
        return {"skipped": True}
    # race window only (first lap start - 2 min .. last lap start + 5 min), CSV: ~5x less data than the
    # full-session JSON (OpenF1 throttled large responses to ~45 KB/s on 2026-11-23)
    w0, w1 = WINDOWS[sk]
    url = (f"https://api.openf1.org/v1/car_data?session_key={sk}&driver_number={drv}"
           f"&date>={w0:%Y-%m-%dT%H:%M:%S}&date<={w1:%Y-%m-%dT%H:%M:%S}&csv=true")
    t = time.perf_counter()
    payload = get(url)
    import io
    df = pd.read_csv(io.BytesIO(payload)) if payload.strip() not in (b"", b"[]") else pd.DataFrame(columns=COLS)
    df = df.reindex(columns=COLS)
    if len(df):
        df["date"] = pd.to_datetime(df["date"], format="ISO8601", utc=True)
        for c in COLS[1:]:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
        df = df.sort_values("date")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)
    rec = {"session_key": sk, "driver_number": drv, "url": url, "rows": len(df), "bytes": len(payload),
           "sha256": hashlib.sha256(payload).hexdigest(), "seconds": round(time.perf_counter() - t, 1)}
    with open(OUT / "manifest.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def late_pairs():
    """Late-2026 races already acquired for official scoring (after any V10 recipe was frozen)."""
    p = L.ROOT / "artifacts/datasets/season-2026-late-v3/laps.parquet"
    if not p.exists():
        return []
    d = pd.read_parquet(p, columns=["session_key", "driver_number", "date_start"])
    d["date_start"] = pd.to_datetime(d.date_start, utc=True, errors="coerce")
    for sk, g in d.groupby("session_key"):
        WINDOWS[int(sk)] = (g.date_start.min() - pd.Timedelta(minutes=2), g.date_start.max() + pd.Timedelta(minutes=5))
    return sorted({(int(s), int(n)) for s, n in zip(d.session_key, d.driver_number)})


def main():
    if "--late" in sys.argv:  # scoring use: no BLOCKED filter (the races are already the frozen test)
        todo = late_pairs()
        for sk, drv in todo:
            fetch_one(sk, drv)
        print("LATE DONE", len(todo), flush=True)
        return
    todo = pairs()
    if "--probe" in sys.argv:
        print(len(todo), "session-driver pairs;", fetch_one(*todo[-1]))
        return
    t0 = time.time()
    for attempt in range(3):  # later passes retry pairs that failed
        failed = []
        for i, (sk, drv) in enumerate(todo):
            if sk in BLOCKED:
                continue
            try:
                r = fetch_one(sk, drv)
            except Exception as e:  # noqa: BLE001
                print(f"  FAILED {sk}/{drv}: {e}", flush=True)
                failed.append((sk, drv))
                continue
            if not r.get("skipped") and i % 20 == 0:
                print(f"{i}/{len(todo)} {sk}/{drv} rows {r['rows']} {r['bytes'] / 1e6:.1f} MB "
                      f"elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
        if not failed:
            break
        print(f"pass {attempt + 1}: {len(failed)} failed, retrying in 10 min", flush=True)
        time.sleep(600)
        todo = failed
    print("DONE", "missing:", len(failed), flush=True)


if __name__ == "__main__":
    main()
