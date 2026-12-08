"""Replay any race: download it from OpenF1, run a saved next-lap model on every lap, write an HTML replay.

    python v4/replay_race.py --key 11436
    python v4/replay_race.py --year 2026 --event "Abu Dhabi"
    python v4/replay_race.py --key 11436 --from-dir v4/preview/11436/raw --model v4/models/v11_live/next_lap

Pipeline (identical to preview_live_models.py): OpenF1 raw json -> parser_shim.fix_raw (2026 "VSC ENDING"
wording) -> data.normalize_session (unchanged V3 parser) -> available_at / lap_end_time shifted back by the
model recipe's timing tol -> predictor.features_from_raw -> V4Predictor.predict_features on every eligible
target lap, compared with "repeat last clean lap" (v4lib.REFERENCES["last_clean"]).

80% ranges: the predictor's stored calibration (binned conformal quantiles) blended with this race's own
residuals published before each lap's start, exactly as V4Predictor.predict does live. Skipped (and said so)
when the model has no calibration.

Downloads go to v4/replay_cache/<key>/raw/ (skipped when already present). --from-dir uses an existing raw
folder laid out as <dir>/session.json + <dir>/<year>/<key>/<endpoint>.json. Nothing is trained; CatBoost
predicts on the CPU. Outputs: <out>/<key>_forecasts.parquet and <out>/<key>.html (self-contained).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import v6  # noqa: E402
import predictor as P  # noqa: E402
import intervals as I  # noqa: E402
import parser_shim  # noqa: E402
import vscfix_data as F  # noqa: E402
sys.path.insert(0, str(L.ROOT / "src"))
from pitwall_bench import data  # noqa: E402

CACHE_DIR = HERE / "replay_cache"
DEFAULT_MODEL = HERE / "models" / "v11_live" / "next_lap"
DEFAULT_OUT = HERE / "replays"
V3_PARSER_SHA = "12fb1fed18fd8191263f79e755f6bffb6baa1776cb7ce671498ca4a49ef0bd65"
DRIVER_ARCHIVE = L.ROOT / "artifacts/datasets/drivers-v9/raw"
# Grand Prix names when the meeting listing is not on disk (only used for the page title)
GP_NAMES = {"Yas Marina Circuit": "Abu Dhabi", "Lusail": "Qatar", "Las Vegas": "Las Vegas", "Interlagos": "São Paulo",
            "Mexico City": "Mexico City", "Austin": "United States", "Miami": "Miami", "Monza": "Italian",
            "Imola": "Emilia Romagna", "Baku": "Azerbaijan", "Singapore": "Singapore", "Suzuka": "Japanese",
            "Sakhir": "Bahrain", "Jeddah": "Saudi Arabian", "Melbourne": "Australian", "Shanghai": "Chinese",
            "Monte Carlo": "Monaco", "Montreal": "Canadian", "Catalunya": "Spanish", "Madring": "Spanish",
            "Spielberg": "Austrian", "Silverstone": "British", "Spa-Francorchamps": "Belgian",
            "Hungaroring": "Hungarian", "Zandvoort": "Dutch"}


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- data acquisition
def _norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def resolve_event(year: int, event: str) -> int:
    """Race session_key for a year + event name (matches meeting name, country, location, circuit)."""
    client = data.OpenF1Client(CACHE_DIR / "_listings", min_interval=2.0, retries=5, timeout=45.0)
    sessions = client.fetch("sessions", {"year": year, "session_name": "Race"}, f"sessions_{year}.json", refresh=True)
    try:
        meetings = {m["meeting_key"]: m for m in
                    client.fetch("meetings", {"year": year}, f"meetings_{year}.json", refresh=True)}
    except Exception as e:  # meeting names are a convenience only
        log("meetings listing unavailable:", e)
        meetings = {}
    q = _norm(event)
    hits = []
    for s in sessions:
        if s.get("is_cancelled"):
            continue
        m = meetings.get(s.get("meeting_key"), {})
        fields = [s.get("country_name"), s.get("location"), s.get("circuit_short_name"), s.get("country_code"),
                  m.get("meeting_name"), m.get("meeting_official_name"), GP_NAMES.get(s.get("circuit_short_name"))]
        if any(q and q in _norm(f) for f in fields if f):
            hits.append((s, m))
    if len(hits) != 1:
        listing = [f"{s['session_key']}: {m.get('meeting_name') or s.get('location')} ({s.get('date_start', '')[:10]})"
                   for s, m in (hits or [(s, meetings.get(s.get('meeting_key'), {})) for s in sessions])]
        raise SystemExit(f"{'No' if not hits else 'Several'} {year} races match {event!r}:\n  " + "\n  ".join(listing))
    s, m = hits[0]
    log(f"resolved {year} {event!r} -> session_key {s['session_key']} ({m.get('meeting_name') or s.get('location')})")
    return int(s["session_key"])


def download(key: int, refresh: bool = False) -> Path:
    """Fetch session + all parser endpoints (+ drivers, meeting) into replay_cache/<key>/raw. Cached files are
    re-used after their checksum/URL check (OpenF1Client) unless refresh."""
    base = CACHE_DIR / str(key)
    raw_dir = base / "raw"
    if hashlib.sha256((L.ROOT / "src/pitwall_bench/data.py").read_bytes()).hexdigest() != V3_PARSER_SHA:
        log("WARNING: src/pitwall_bench/data.py differs from the V3 parser the models were trained with")
    client = data.OpenF1Client(base, min_interval=2.0, retries=5, timeout=45.0)
    sess = client.fetch("sessions", {"session_key": key}, "session.json", refresh)
    if not sess:
        raise SystemExit(f"session {key} is not listed on OpenF1")
    s = sess[0]
    if str(s.get("session_name", "Race")) != "Race":
        log(f"WARNING: session {key} is a {s.get('session_name')!r}, not a Race")
    year = int(s.get("year") or str(s["date_start"])[:4])
    counts = {ep: len(client.fetch(ep, {"session_key": key}, f"{year}/{key}/{ep}.json", refresh))
              for ep in data.ENDPOINTS}
    log("downloaded/cached rows:", counts)
    if not counts.get("laps"):
        raise SystemExit(f"OpenF1 has no laps for session {key} yet")
    for ep, params, rel in [("drivers", {"session_key": key}, f"{year}/{key}/drivers.json"),
                            ("meetings", {"meeting_key": s.get("meeting_key")}, "meeting.json")]:
        try:  # names only; the replay works without them
            client.fetch(ep, params, rel, refresh)
        except Exception as e:
            log(f"{ep} unavailable ({e}); continuing")
    return raw_dir


def load_raw(raw_dir: Path, key: int | None):
    sess = json.loads((raw_dir / "session.json").read_text(encoding="utf-8"))
    sess = sess[0] if isinstance(sess, list) else sess
    if key is not None and int(sess["session_key"]) != key:
        raise SystemExit(f"{raw_dir / 'session.json'} is session {sess['session_key']}, not {key}")
    key = int(sess["session_key"])
    cands = [d for d in raw_dir.glob(f"*/{key}") if d.is_dir() and (d / "laps.json").exists()]
    if not cands:
        raise SystemExit(f"no <year>/{key}/laps.json under {raw_dir}")
    rd = cands[0]
    missing = [ep for ep in data.ENDPOINTS if not (rd / f"{ep}.json").exists()]
    if missing:
        raise SystemExit(f"missing endpoint files in {rd}: {missing}")
    raw = {ep: json.loads((rd / f"{ep}.json").read_text(encoding="utf-8")) for ep in data.ENDPOINTS}
    return key, sess, rd, raw


def driver_names(rd: Path, key: int) -> tuple[dict, str]:
    """{driver_number: {code, name, team, colour}} from this session's drivers.json, else the latest
    earlier session in the local drivers archive."""
    src, note = rd / "drivers.json", "this session"
    if not (src.exists() and json.loads(src.read_text(encoding="utf-8"))):
        src = DRIVER_ARCHIVE / str(key) / "drivers.json"
        if not src.exists():
            earlier = sorted((int(p.parent.name) for p in DRIVER_ARCHIVE.glob("*/drivers.json")
                              if p.parent.name.isdigit() and int(p.parent.name) < key), reverse=True)
            src = DRIVER_ARCHIVE / str(earlier[0]) / "drivers.json" if earlier else None
            note = "an earlier session's driver list"
    names = {}
    if src is not None and src.exists():
        for d in json.loads(src.read_text(encoding="utf-8")):
            names[str(d["driver_number"])] = {"code": d.get("name_acronym"), "name": d.get("full_name"),
                                              "team": d.get("team_name"), "colour": d.get("team_colour")}
    return names, note if names else "none"


def meeting_name(raw_dir: Path, sess: dict) -> str:
    f = raw_dir / "meeting.json"
    if f.exists():
        m = json.loads(f.read_text(encoding="utf-8"))
        if m and m[0].get("meeting_name"):
            return str(m[0]["meeting_name"])
    gp = GP_NAMES.get(sess.get("circuit_short_name"))
    return f"{gp} Grand Prix" if gp else f"{sess.get('location') or sess.get('country_name')} race"


# ---------------------------------------------------------------- training coverage
def _known_session_dates() -> dict[int, pd.Timestamp]:
    out = {}
    for f in sorted(F.LATE_RAW.glob("sessions_2026_*.json")):
        if f.name.endswith(".meta.json"):
            continue
        for s in json.loads(f.read_text(encoding="utf-8")):
            out[int(s["session_key"])] = pd.Timestamp(s["date_start"])
    for f in list(HERE.glob("preview/*/raw/session.json")) + list(CACHE_DIR.glob("*/raw/session.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        for x in (s if isinstance(s, list) else [s]):
            out.setdefault(int(x["session_key"]), pd.Timestamp(x["date_start"]))
    return out


def training_cutoff(model_dir: Path, override: str | None):
    """(latest training race start, description) from the model's SOURCE.json; (None, why) if unknown."""
    if override:
        return pd.Timestamp(override, tz="UTC"), f"given on the command line ({override})"
    src = next((p for p in [model_dir / "SOURCE.json", model_dir.parent / "SOURCE.json"] if p.exists()), None)
    if src is None:
        return None, "no SOURCE.json next to the model"
    meta = json.loads(src.read_text(encoding="utf-8"))
    keys = [int(k) for k in meta.get("late_2026_races", [])]
    dates = [pd.read_parquet(F.EXTERNAL_FIXED, columns=["session_date"]).session_date.max()] \
        if F.EXTERNAL_FIXED.exists() else []
    known = _known_session_dates()
    unknown = [k for k in keys if k not in known]
    if unknown:
        return None, f"dates of training races {unknown} not found locally"
    dates += [known[k] for k in keys]
    if not dates:
        return None, "SOURCE.json lists no dated training races"
    cut = max(pd.Timestamp(d).tz_convert("UTC") if pd.Timestamp(d).tzinfo else pd.Timestamp(d, tz="UTC")
              for d in dates)
    return cut, str(meta.get("training", "")).strip()


# ---------------------------------------------------------------- prediction
def predict_race(raw_dir: Path, sess: dict, raw: dict, model_dir: Path):
    key = int(sess["session_key"])
    raw = parser_shim.fix_raw(raw)
    race = data.normalize_session(sess, raw)
    if race.empty:
        raise SystemExit("no laps after normalisation")
    rc = {key: raw["race_control"]}
    F.patch_modules()
    v6.RAW_DIRS[:] = [raw_dir]  # sector / speed-trap values for this session come only from these files
    p = P.V4Predictor.load(model_dir)
    tol = float(p.recipe.get("timing", {}).get("tol_seconds", 0.0))
    frame = race.copy()
    for c in ["available_at", "lap_end_time"]:
        frame[c] = pd.to_datetime(frame[c], utc=True, errors="coerce") - pd.to_timedelta(tol, unit="s")
    log(f"features for {len(frame)} laps (timing tol {tol:g} s) ...")
    feat = P.features_from_raw(frame, rc)
    elig = feat.loc[feat.target_eligible].copy().reset_index(drop=True)
    if elig.empty:
        raise SystemExit("no eligible target laps in this race")
    log(f"predicting {len(elig)} eligible laps on CPU ...")
    pred = p.predict_features(elig)
    out = pd.DataFrame({"driver": pd.to_numeric(elig.driver_number).astype(int).to_numpy(),
                        "lap": pd.to_numeric(elig.lap_number).astype(int).to_numpy(),
                        "actual": elig.target_lap_time.to_numpy(float),
                        "forecast": np.asarray(pred, float),
                        "last_clean": np.asarray(L.REFERENCES["last_clean"](elig), float)})
    ranges = "none"
    out["lo80"] = np.nan
    out["hi80"] = np.nan
    cal = p.calibration
    if cal and "80" in cal.get("quantiles", {}):
        # same as V4Predictor.predict: historical binned quantiles, blended with this race's residuals on laps
        # published (label_available_at) at or before each lap's prediction time (live window 100, min 30)
        qlo, qhi = I.LEVELS["80"]
        b = np.searchsorted(np.asarray(cal["edges"]), I.difficulty(elig))
        lo = np.asarray(cal["quantiles"]["80"]["lo"], float)[b].copy()
        hi = np.asarray(cal["quantiles"]["80"]["hi"], float)[b].copy()
        resid = out.actual.to_numpy() - out.forecast.to_numpy()
        avail = L._secs(elig.label_available_at)
        order = np.argsort(avail, kind="stable")
        avail, resid_o = avail[order], resid[order]
        starts = L._secs(elig.prediction_time)
        W, N, WT = p.LIVE_WINDOW, p.LIVE_MIN, p.LIVE_WEIGHT
        for k, t in enumerate(starts):
            n = np.searchsorted(avail, t, side="right")
            live = resid_o[max(0, n - W):n]
            live = live[np.isfinite(live)]
            if len(live) >= N:
                lo[k] = (1 - WT) * lo[k] + WT * min(np.quantile(live, qlo), lo[k])
                hi[k] = (1 - WT) * hi[k] + WT * max(np.quantile(live, qhi), hi[k])
        out["lo80"], out["hi80"] = out.forecast + lo, out.forecast + hi
        ranges = f"calibrated (n={cal.get('n')}) + live blend {W}/{N}/{WT}"
    out = out.sort_values(["driver", "lap"]).reset_index(drop=True)
    return race, out, p, tol, ranges


def metrics(f: pd.DataFrame) -> dict:
    ok = np.isfinite(f.actual) & np.isfinite(f.forecast) & np.isfinite(f.last_clean)
    g = f.loc[ok]
    if g.empty:
        return None
    em, eb = (g.actual - g.forecast).abs(), (g.actual - g.last_clean).abs()
    m = {"targets": int(ok.sum()), "mae": float(em.mean()), "mae_last": float(eb.mean()),
         "within_half_s": float((em <= 0.5).mean()), "within_half_s_last": float((eb <= 0.5).mean()),
         "share_better": float((em < eb).mean()), "range80_hit": None, "range80_width": None}
    r = g.loc[g.lo80.notna() & g.hi80.notna()]
    if len(r):
        m["range80_hit"] = float(((r.actual >= r.lo80) & (r.actual <= r.hi80)).mean())
        m["range80_width"] = float((r.hi80 - r.lo80).mean())
    return m


# ---------------------------------------------------------------- page
def r3(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


def page_data(sess, race, fc, names, names_note, model_name, tol, ranges, summary, cutoff, cutoff_desc,
              training_races, title):
    race_date = pd.Timestamp(sess["date_start"])
    race_date = race_date.tz_convert("UTC") if race_date.tzinfo else race_date.tz_localize("UTC")
    in_training = None if cutoff is None else bool(race_date.normalize() <= cutoff.normalize())
    counts = race.groupby("lap_number").driver_number.nunique()
    race_laps = int(max([lap for lap, n in counts.items() if n >= 2] or [int(race.lap_number.max())]))
    drivers = {}
    fmap = {(int(r.driver), int(r.lap)): r for r in fc.itertuples()}
    for d, g in race.groupby("driver_number"):
        d = int(d)
        g = g.sort_values("lap_number")
        laps = []  # [lap, actual, forecast, last_clean, lo80, hi80]
        for r in g.itertuples():
            lap = int(r.lap_number)
            row = [lap, r3(r.lap_duration)]
            m = fmap.get((d, lap))
            row += [None] * 4 if m is None else [r3(m.forecast), r3(m.last_clean), r3(m.lo80), r3(m.hi80)]
            laps.append(row)
        stints = (g.dropna(subset=["stint_number"]).groupby("stint_number")
                  .agg(first=("lap_number", "min"), last=("lap_number", "max"), compound=("compound", "first"))
                  .reset_index(drop=True))
        mine = fc.loc[fc.driver.eq(d)]
        drivers[str(d)] = {"laps": laps,
                           "pits": g.loc[g.is_pit_in_lap.astype("boolean").fillna(False), "lap_number"].astype(int).tolist(),
                           "stints": [{"from": int(s["first"]), "to": int(s["last"]), "compound": str(s["compound"])}
                                      for s in stints.to_dict("records")],
                           "summary": metrics(mine) if len(mine) else None}
    caution = sorted(int(x) for x in race.loc[race.is_neutralized.astype("boolean").fillna(False), "lap_number"].unique())
    # caution shading: laps the leader-ish field ran neutralised (>= half the cars on that lap)
    neut = race.groupby("lap_number").is_neutralized.mean()
    caution = [int(lap) for lap in caution if neut.get(lap, 0) >= 0.5]
    return {
        "race": {"key": int(sess["session_key"]), "title": title, "year": int(race_date.year),
                 "circuit": sess.get("circuit_short_name"), "country": sess.get("country_name"),
                 "date": str(race_date.date()), "race_laps": race_laps},
        "model": {"name": model_name, "tol": tol, "ranges": ranges != "none", "ranges_note": ranges,
                  "training_races": training_races,
                  "cutoff": None if cutoff is None else str(cutoff.date()), "cutoff_desc": cutoff_desc},
        "in_training": in_training, "summary": summary, "names": names, "names_note": names_note,
        "caution_laps": caution, "drivers": drivers,
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  --bg: #eef0f3; --surface: #ffffff; --sunken: #f6f7f9; --ink: #0f1318; --ink-2: #47505b; --muted: #6b7480;
  --rule: #d9dde3; --rule-2: #c4cad2;
  --model: #1b5fd6; --band: rgba(27,95,214,.14); --base: #d4581f;
  --caution: rgba(240,176,0,.20); --caution-ink: #8a6100;
  --board: #f2c200; --board-ink: #111111; --good: #11823f; --bad: #c2362e;
  --warn-bg: #fff4d6; --warn-rule: #e0b100; --ok-bg: #e7f4ec; --ok-rule: #2e9a5a;
  --display: "Saira Condensed", "Arial Narrow", "Roboto Condensed", "Segoe UI", sans-serif;
  --body: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --mono: ui-monospace, "Cascadia Mono", "SF Mono", Consolas, Menlo, monospace;
  --shadow: 0 1px 0 rgba(15,19,24,.04), 0 8px 24px rgba(15,19,24,.06);
  color-scheme: light;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #0c0f13; --surface: #141920; --sunken: #10141a; --ink: #e8ecf1; --ink-2: #a9b2bd; --muted: #8a94a1;
  --rule: #232a33; --rule-2: #313a45;
  --model: #4d93f5; --band: rgba(77,147,245,.22); --base: #f07c46;
  --caution: rgba(240,176,0,.13); --caution-ink: #e8b93a;
  --board: #f5c518; --good: #3dcc7d; --bad: #f2675d;
  --warn-bg: #2a2208; --warn-rule: #a88200; --ok-bg: #0f2418; --ok-rule: #2e9a5a;
  --shadow: 0 1px 0 rgba(0,0,0,.3), 0 10px 30px rgba(0,0,0,.35); color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #0c0f13; --surface: #141920; --sunken: #10141a; --ink: #e8ecf1; --ink-2: #a9b2bd; --muted: #8a94a1;
  --rule: #232a33; --rule-2: #313a45;
  --model: #4d93f5; --band: rgba(77,147,245,.22); --base: #f07c46;
  --caution: rgba(240,176,0,.13); --caution-ink: #e8b93a;
  --board: #f5c518; --good: #3dcc7d; --bad: #f2675d;
  --warn-bg: #2a2208; --warn-rule: #a88200; --ok-bg: #0f2418; --ok-rule: #2e9a5a;
  --shadow: 0 1px 0 rgba(0,0,0,.3), 0 10px 30px rgba(0,0,0,.35); color-scheme: dark }
* { box-sizing: border-box }
body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.55 var(--body); -webkit-font-smoothing: antialiased }
.wrap { max-width: 1120px; margin: 0 auto; padding: 0 16px 40px }
h1, h2 { font-family: var(--display); margin: 0; line-height: 1; letter-spacing: .01em; text-transform: uppercase }
h1 { font-size: clamp(34px, 7vw, 64px); font-weight: 800 }
h2 { font-size: 22px; font-weight: 700 }
p { margin: 0 }
.num { font-family: var(--mono); font-variant-numeric: tabular-nums }
.eyebrow { font: 600 12px/1 var(--mono); letter-spacing: .14em; text-transform: uppercase; color: var(--muted) }
header.hero { padding: 28px 0 18px; display: grid; gap: 10px }
.sub { color: var(--ink-2); font-size: 15px }
.banner { border: 1px solid var(--warn-rule); border-left-width: 5px; background: var(--warn-bg); padding: 12px 14px; border-radius: 4px; font-weight: 600; margin: 4px 0 18px }
.banner.ok { border-color: var(--ok-rule); background: var(--ok-bg); font-weight: 500 }
.banner.unk { border-color: var(--rule-2); background: var(--sunken); font-weight: 500 }
.card { background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; box-shadow: var(--shadow); overflow: hidden; margin-bottom: 18px }
.kpirow { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)) }
.kpi { padding: 14px 16px; display: grid; gap: 4px; min-width: 0 }
.kpi + .kpi { border-left: 1px solid var(--rule) }
.kpi b { font: 600 26px/1.1 var(--mono); letter-spacing: -.02em }
.kpi b small { font-size: .5em; color: var(--ink-2); margin-left: 3px; letter-spacing: 0 }
.kpi span { font-size: 12.5px; color: var(--ink-2); line-height: 1.35 }
@media (max-width: 720px) { .kpirow { grid-template-columns: repeat(2, minmax(0, 1fr)) } .kpi:nth-child(3) { border-left: 0 } .kpi:nth-child(n+3) { border-top: 1px solid var(--rule) } }
.modelline { padding: 10px 16px; border-top: 1px solid var(--rule); background: var(--sunken); font-size: 13px; color: var(--ink-2) }
.bar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 16px; padding: 12px 16px; border-bottom: 1px solid var(--rule) }
.bar label { font: 600 12px var(--mono); letter-spacing: .1em; text-transform: uppercase; color: var(--muted) }
select { font: 600 15px var(--body); color: var(--ink); background: var(--surface); border: 1px solid var(--rule-2); border-radius: 4px; height: 36px; padding: 0 8px; max-width: 100% }
.who { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 12px; padding: 12px 16px 0 }
.who h2 { font-size: 28px }
.who span { color: var(--ink-2); font-size: 13px }
.legend { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 12.5px; color: var(--ink-2); padding: 8px 16px 0 }
.legend i { display: inline-block; width: 16px; height: 0; border-top: 2px solid; vertical-align: 3px; margin-right: 6px }
.legend i.dot { width: 8px; height: 8px; border: 0; border-radius: 50%; background: var(--ink); vertical-align: 0 }
.legend i.band { height: 10px; border: 0; background: var(--band); vertical-align: -1px }
.legend i.sc { height: 10px; border: 0; background: var(--caution); vertical-align: -1px }
.chartbox { position: relative; padding: 8px 16px 4px }
svg { display: block; width: 100%; height: auto; overflow: visible }
svg text { font: 10.5px var(--mono); fill: var(--muted) }
.tip { position: absolute; pointer-events: none; background: var(--surface); color: var(--ink); border: 1px solid var(--rule-2); border-radius: 5px; padding: 8px 10px; font: 12px/1.5 var(--mono); box-shadow: var(--shadow); min-width: 170px; z-index: 3 }
.tip b { font-family: var(--body) }
.tip .r { display: flex; justify-content: space-between; gap: 14px }
.tip .k { color: var(--ink-2) }
.note { font-size: 13px; color: var(--ink-2); padding: 4px 16px 14px }
.tablewrap { overflow-x: auto }
table { border-collapse: collapse; width: 100%; font-size: 13.5px }
th { text-align: right; font: 600 11px/1.2 var(--mono); letter-spacing: .08em; text-transform: uppercase; color: var(--muted); padding: 10px 10px 8px; border-bottom: 1px solid var(--rule); white-space: nowrap; cursor: pointer; user-select: none }
th:first-child, td:first-child { text-align: left }
td { padding: 6px 10px; border-bottom: 1px solid var(--rule); text-align: right; white-space: nowrap; font-family: var(--mono); font-variant-numeric: tabular-nums }
tbody tr { cursor: pointer }
tbody tr:hover { background: var(--sunken) }
tbody tr[aria-selected="true"] { background: var(--band) }
.drv { display: inline-flex; align-items: center; gap: 8px; font: 700 14px var(--display); letter-spacing: .06em }
.drv i { width: 4px; height: 16px; border-radius: 1px; background: var(--muted) }
.good { color: var(--good) } .bad { color: var(--bad) } .mut { color: var(--muted) }
@media (max-width: 560px) { table { font-size: 12.5px } th, td { padding-left: 6px; padding-right: 6px } th { letter-spacing: .02em } }
.cardhead { padding: 14px 16px 6px; display: grid; gap: 4px }
footer { color: var(--muted); font-size: 12.5px; display: grid; gap: 6px; padding-top: 6px }
:focus-visible { outline: 2px solid var(--model); outline-offset: 2px }
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div class="eyebrow">Pitwall race replay · next-lap forecasts</div>
    <h1 id="title"></h1>
    <p class="sub" id="sub"></p>
  </header>
  <div class="banner" id="banner" role="note"></div>
  <section class="card" aria-label="Race summary">
    <div class="kpirow" id="kpis"></div>
    <div class="modelline" id="modelline"></div>
  </section>
  <section class="card" aria-labelledby="who-h">
    <div class="bar"><label for="pick">Driver</label><select id="pick"></select>
      <button type="button" id="prevd" aria-label="Previous driver" style="height:36px;min-width:36px">&#9664;</button>
      <button type="button" id="nextd" aria-label="Next driver" style="height:36px;min-width:36px">&#9654;</button></div>
    <div class="who" id="who"></div>
    <div class="legend" id="legend"></div>
    <div class="chartbox"><svg id="chart" role="img" aria-label="Lap times for the selected driver: actual versus forecast"></svg><div class="tip" id="tip" hidden></div></div>
    <p class="note" id="chartnote"></p>
  </section>
  <section class="card" aria-labelledby="tbl-h">
    <div class="cardhead"><h2 id="tbl-h">Per-driver errors</h2><p class="sub" style="font-size:13px">Average miss on the driver's scored laps. Click a row to chart that driver; click a header to sort.</p></div>
    <div class="tablewrap"><table><thead id="thead"></thead><tbody id="tbody"></tbody></table></div>
  </section>
  <footer id="foot"></footer>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
(() => {
const D = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const lapTime = s => s == null ? "—" : (s >= 60 ? Math.floor(s / 60) + ":" + (s % 60).toFixed(3).padStart(6, "0") : s.toFixed(3));
const signed = (x, d = 3) => (x > 0 ? "+" : x < 0 ? "−" : "±") + Math.abs(x).toFixed(d);
const pct = x => x == null ? "—" : Math.round(x * 100) + "%";
const nm = d => D.names[d] || { code: "#" + d, name: "Car " + d, team: "", colour: null };
const colour = d => { const c = nm(d).colour; return c && /^[0-9a-fA-F]{6}$/.test(c) ? "#" + c : "var(--muted)" };
const R = D.race, M = D.model, S = D.summary;

document.title = `${R.title} ${R.year} · race replay`;
$("title").textContent = `${R.title} ${R.year}`;
$("sub").textContent = `${R.circuit} · ${R.date} · ${R.race_laps} laps · OpenF1 session ${R.key}`;
const bn = $("banner");
if (D.in_training === true) bn.textContent = "This race was in the model's training data: errors are optimistic. Out-of-sample results: see the site.";
else if (D.in_training === false) { bn.className = "banner ok"; bn.textContent = `Out of sample: the model's latest training race started on ${M.cutoff}, before this race, so these errors are honest.` }
else { bn.className = "banner unk"; bn.textContent = `Training coverage unknown (${M.cutoff_desc}). Treat these errors as possibly optimistic.` }

const kp = [
  [S.mae.toFixed(3), "s", `average miss per lap, vs ${S.mae_last.toFixed(3)} s for repeating the driver's last clean lap (${Math.round((1 - S.mae / S.mae_last) * 100)}% closer)`],
  [pct(S.within_half_s), "", `of forecasts within 0.5 s (last clean lap: ${pct(S.within_half_s_last)})`],
  [S.targets.toLocaleString(), "", `green-flag laps forecast and scored; the forecast was closer than the last-lap guess on ${pct(S.share_better)}`],
  M.ranges ? [pct(S.range80_hit), "", `inside the 80% range (average width ${S.range80_width.toFixed(2)} s)`]
           : ["—", "", "no 80% ranges: this model has no stored calibration"],
];
$("kpis").innerHTML = kp.map(([v, u, t]) => `<div class="kpi"><b>${v}${u ? `<small>${u}</small>` : ""}</b><span>${esc(t)}</span></div>`).join("");
$("modelline").innerHTML = `Model <b class="num">${esc(M.name)}</b>, forecast issued ${M.tol ? M.tol + " s into" : "at the start of"} each lap from data published by then` +
  (M.training_races ? ` · trained on ${M.training_races} races` : "") + (M.cutoff ? ` up to ${M.cutoff}` : "") + ".";

/* ---------- driver picker ---------- */
const order = Object.keys(D.drivers).filter(d => D.drivers[d].summary).sort((a, b) => D.drivers[a].summary.mae - D.drivers[b].summary.mae);
const rest = Object.keys(D.drivers).filter(d => !D.drivers[d].summary);
const all = order.concat(rest);
let DRV = new URLSearchParams(location.hash.slice(1)).get("d");
if (!D.drivers[DRV]) DRV = order[0] || all[0];
$("pick").innerHTML = all.map(d => `<option value="${d}">${esc(nm(d).code)} · ${esc(nm(d).name || "")}${D.drivers[d].summary ? "" : " (no scored laps)"}</option>`).join("");
const pickDriver = d => { DRV = d; $("pick").value = d; try { history.replaceState(null, "", "#d=" + d) } catch (e) {} renderChart(); markRow() };
$("pick").onchange = e => pickDriver(e.target.value);
const step = k => pickDriver(all[(all.indexOf(DRV) + k + all.length) % all.length]);
$("prevd").onclick = () => step(-1); $("nextd").onclick = () => step(1);
for (const b of [$("prevd"), $("nextd")]) b.style.cssText += ";border:1px solid var(--rule-2);background:var(--surface);color:var(--ink);border-radius:4px;cursor:pointer";

$("legend").innerHTML = `<span><i class="dot"></i>Actual lap</span><span><i style="border-color:var(--model)"></i>Forecast</span>` +
  (M.ranges ? `<span><i class="band"></i>80% range</span>` : "") +
  `<span><i style="border-color:var(--base);border-top-style:dashed"></i>Repeat last clean lap</span><span><i class="sc"></i>SC / VSC</span>`;

function quant(a, q) { const s = [...a].sort((x, y) => x - y); return s[Math.max(0, Math.min(s.length - 1, Math.round(q * (s.length - 1))))] }
function rowOf(dr, lap) { return dr.laps.find(l => l[0] === lap) }
const COMP = c => ({ SOFT: "Soft", MEDIUM: "Medium", HARD: "Hard", INTERMEDIATE: "Inter", WET: "Wet" }[c] || c);
function tyreAt(dr, lap) { const s = dr.stints.find(s => lap >= s.from && lap <= s.to); return s ? `${COMP(s.compound)}, stint lap ${lap - s.from + 1}` : "" }

function renderChart() {
  const dr = D.drivers[DRV], n = nm(DRV), s = dr.summary;
  $("who").innerHTML = `<h2 style="color:${colour(DRV)}">${esc(n.code)}</h2><span>${esc(n.name || "")}${n.team ? " · " + esc(n.team) : ""}</span>` +
    (s ? `<span class="num">avg miss ${s.mae.toFixed(3)} s vs ${s.mae_last.toFixed(3)} s last clean lap · ${s.targets} laps</span>` : `<span>no scored laps</span>`);
  const scored = dr.laps.filter(l => l[2] != null && l[1] != null);
  const box = $("chart").parentElement;
  const W = Math.max(300, Math.round(box.clientWidth - 32 || 520)), H = Math.round(Math.min(420, Math.max(240, W * 0.6)));
  const Lm = 52, Rm = 8, T = 10, B = 30;
  const vals = scored.flatMap(l => [l[1], l[2]]);
  const base = vals.length ? vals : dr.laps.map(l => l[1]).filter(v => v != null);
  let lo = quant(base, 0.02) - 0.8, hi = quant(base, 0.98) + 0.8;
  if (!(hi > lo)) { lo = 80; hi = 100 }
  const N = Math.max(R.race_laps, ...dr.laps.map(l => l[0]));
  const x = lap => Lm + (lap - 1) / Math.max(1, N - 1) * (W - Lm - Rm);
  const y = v => T + (1 - (Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo)) * (H - T - B);
  const ink = css("--ink"), muted = css("--muted"), grid = css("--rule");
  let g = "";
  const cw = (W - Lm - Rm) / Math.max(1, N - 1);
  for (const c of D.caution_laps) g += `<rect x="${(x(c) - cw / 2).toFixed(1)}" y="${T}" width="${cw.toFixed(1)}" height="${H - T - B}" fill="var(--caution)"/>`;
  const st = (hi - lo) > 6 ? 2 : (hi - lo) > 3 ? 1 : 0.5;
  for (let v = Math.ceil(lo / st) * st; v <= hi; v += st) g += `<line x1="${Lm}" x2="${W - Rm}" y1="${y(v)}" y2="${y(v)}" stroke="${grid}" stroke-width="1"/><text x="${Lm - 7}" y="${y(v) + 3.5}" text-anchor="end">${lapTime(v).replace(/0+$/, "").replace(/\.$/, "")}</text>`;
  const xt = N > 40 ? 10 : 5;
  for (let k = 1; k <= N; k += (k === 1 ? xt - 1 : xt)) g += `<text x="${x(k)}" y="${H - B + 17}" text-anchor="middle">${k}</text>`;
  g += `<text x="${W - Rm}" y="${H - 3}" text-anchor="end">lap</text>`;
  const seg = pts => { let d = "", prev = null; for (const [lap, v] of pts) { d += (prev !== null && lap === prev + 1 ? "L" : "M") + x(lap).toFixed(1) + " " + y(v).toFixed(1); prev = lap } return d };
  if (M.ranges) {
    const bp = dr.laps.filter(l => l[4] != null && l[5] != null);
    let runs = [], cur = [];
    for (const l of bp) { if (cur.length && l[0] !== cur[cur.length - 1][0] + 1) { runs.push(cur); cur = [] } cur.push(l) }
    if (cur.length) runs.push(cur);
    for (const run of runs) {
      if (run.length === 1) { g += `<line x1="${x(run[0][0])}" x2="${x(run[0][0])}" y1="${y(run[0][5])}" y2="${y(run[0][4])}" stroke="var(--band)" stroke-width="6"/>`; continue }
      const top = run.map(l => `${x(l[0]).toFixed(1)} ${y(l[5]).toFixed(1)}`), bot = run.slice().reverse().map(l => `${x(l[0]).toFixed(1)} ${y(l[4]).toFixed(1)}`);
      g += `<path d="M${top.join("L")}L${bot.join("L")}Z" fill="var(--band)"/>`;
    }
  }
  g += `<path d="${seg(scored.filter(l => l[3] != null).map(l => [l[0], l[3]]))}" fill="none" stroke="var(--base)" stroke-width="1.4" stroke-dasharray="4 3"/>`;
  g += `<path d="${seg(scored.map(l => [l[0], l[2]]))}" fill="none" stroke="var(--model)" stroke-width="2"/>`;
  for (const l of dr.laps) {
    if (l[1] == null) continue;
    const off = l[1] > hi || l[1] < lo, sc = l[2] != null;
    if (off) { const dy = l[1] > hi ? 6 : -6; g += `<path d="M${x(l[0]) - 4} ${y(l[1]) + dy}L${x(l[0]) + 4} ${y(l[1]) + dy}L${x(l[0])} ${y(l[1])}Z" fill="${muted}"/>` }
    else g += sc ? `<circle cx="${x(l[0])}" cy="${y(l[1])}" r="2.7" fill="${ink}"/>` : `<circle cx="${x(l[0])}" cy="${y(l[1])}" r="2.4" fill="var(--surface)" stroke="${muted}" stroke-width="1.2"/>`;
  }
  for (const p of dr.pits) g += `<text x="${x(p)}" y="${H - B - 4}" text-anchor="middle" style="font-weight:700;fill:${ink}">P</text>`;
  g += `<line id="xh" x1="0" x2="0" y1="${T}" y2="${H - B}" stroke="${muted}" stroke-width="1" stroke-dasharray="2 3" visibility="hidden"/>`;
  g += `<rect id="hit" x="${Lm}" y="${T}" width="${W - Lm - Rm}" height="${H - T - B}" fill="transparent"/>`;
  const svg = $("chart");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = g;
  const tip = $("tip"), hit = svg.querySelector("#hit"), xh = svg.querySelector("#xh");
  const move = ev => {
    const pt = svg.getBoundingClientRect(), sx = (ev.clientX - pt.left) / pt.width * W;
    const lap = Math.max(1, Math.min(N, Math.round((sx - Lm) / (W - Lm - Rm) * (N - 1) + 1)));
    const l = rowOf(dr, lap); if (!l) { tip.hidden = true; xh.setAttribute("visibility", "hidden"); return }
    xh.setAttribute("x1", x(lap)); xh.setAttribute("x2", x(lap)); xh.setAttribute("visibility", "visible");
    const rows = [["Actual", lapTime(l[1])]];
    if (l[2] != null) {
      rows.push(["Forecast", lapTime(l[2])], ["Miss", l[1] != null ? signed(l[1] - l[2]) : "—"]);
      if (M.ranges) rows.push(["80% range", l[4] != null ? `${lapTime(l[4])}–${lapTime(l[5])}` : "—"]);
      rows.push(["Last clean lap", lapTime(l[3])]);
    } else rows.push(["", D.caution_laps.includes(lap) ? "SC / VSC lap" : dr.pits.includes(lap) || dr.pits.includes(lap - 1) ? "Pit lap" : lap === 1 ? "Start" : "Not scored"]);
    const ty = tyreAt(dr, lap);
    tip.innerHTML = `<b>Lap ${lap}</b>${ty ? ` <span class="k">${esc(ty)}</span>` : ""}` + rows.map(([k, v]) => `<div class="r"><span class="k">${k}</span><span>${v}</span></div>`).join("");
    tip.hidden = false;
    const bx = box.getBoundingClientRect(), px = ev.clientX - bx.left, py = ev.clientY - bx.top;
    tip.style.left = Math.max(4, Math.min(px + 14, bx.width - tip.offsetWidth - 4)) + "px";
    tip.style.top = Math.max(0, py - tip.offsetHeight - 10) + "px";
  };
  hit.onpointermove = move; hit.onpointerdown = move;
  hit.onpointerleave = () => { tip.hidden = true; xh.setAttribute("visibility", "hidden") };
  $("chartnote").textContent = "Filled dots are scored laps; hollow dots were not forecast or scored (pit laps, safety car / VSC, the start and laps right after restarts). Triangles mark laps off the scale; P marks a pit lap." +
    (M.ranges ? " The shaded band is the 80% range given before the lap." : "");
}

/* ---------- per-driver table ---------- */
const COLS = [
  ["Driver", d => nm(d).code, null],
  ["Laps", d => D.drivers[d].summary?.targets, v => v ?? "—"],
  ["Avg miss", d => D.drivers[d].summary?.mae, v => v == null ? "—" : v.toFixed(3)],
  ["Last clean", d => D.drivers[d].summary?.mae_last, v => v == null ? "—" : v.toFixed(3)],
  ["≤ 0.5 s", d => D.drivers[d].summary?.within_half_s, pct],
].concat(M.ranges ? [["In 80%", d => D.drivers[d].summary?.range80_hit, pct]] : []);
let sortK = 2, sortDir = 1;
function renderTable() {
  $("thead").innerHTML = "<tr>" + COLS.map((c, i) => `<th data-i="${i}" aria-sort="${i === sortK ? (sortDir > 0 ? "ascending" : "descending") : "none"}">${c[0]}${i === sortK ? (sortDir > 0 ? " ▲" : " ▼") : ""}</th>`).join("") + "</tr>";
  const rows = all.slice().sort((a, b) => {
    const va = COLS[sortK][1](a), vb = COLS[sortK][1](b);
    if (va == null && vb == null) return 0; if (va == null) return 1; if (vb == null) return -1;
    return (va < vb ? -1 : va > vb ? 1 : 0) * sortDir;
  });
  $("tbody").innerHTML = rows.map(d => {
    const s = D.drivers[d].summary;
    const cls = s ? (s.mae < s.mae_last ? "good" : "bad") : "mut";
    return `<tr tabindex="0" data-d="${d}" aria-selected="${d === DRV}">` + COLS.map((c, i) => {
      if (i === 0) return `<td><span class="drv"><i style="background:${colour(d)}"></i>${esc(nm(d).code)}</span></td>`;
      return `<td class="${i === 2 ? cls : ""}">${c[2](c[1](d))}</td>`;
    }).join("") + "</tr>";
  }).join("");
  $("thead").querySelectorAll("th").forEach(th => th.onclick = () => { const i = +th.dataset.i; sortDir = i === sortK ? -sortDir : 1; sortK = i; renderTable() });
  $("tbody").querySelectorAll("tr").forEach(tr => {
    const go = () => { pickDriver(tr.dataset.d); $("chart").scrollIntoView({ block: "nearest", behavior: "smooth" }) };
    tr.onclick = go; tr.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go() } };
  });
}
function markRow() { $("tbody").querySelectorAll("tr").forEach(tr => tr.setAttribute("aria-selected", tr.dataset.d === DRV)) }

$("foot").innerHTML = [
  "Scored laps are green-flag racing laps on dry tyres with at least three earlier clean laps; pit laps, safety car / VSC laps and laps right after restarts are excluded. Avg miss = mean |actual − forecast|. Green avg miss beats repeating the driver's last clean lap; red does not.",
  M.ranges ? "80% ranges: calibrated on past forecast misses in similar situations (traffic, pace spread), blended with this race's own misses published before each lap." : "",
  `Timing data: OpenF1 (unofficial, not associated with Formula 1). Driver names from ${esc(D.names_note)}. Generated ${D.generated}.`,
].filter(Boolean).map(t => `<div>${t}</div>`).join("");

$("pick").value = DRV;
renderChart(); renderTable();
let rz = null;
window.addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(renderChart, 150) });
const mq = window.matchMedia("(prefers-color-scheme: dark)");
if (mq.addEventListener) mq.addEventListener("change", renderChart);
})();
</script>
</body>
</html>
"""


def back_link_html(href: str, label: str = "← All replays") -> str:
    h = href.replace("&", "&amp;").replace('"', "&quot;")
    return (f'<a href="{h}" style="display:inline-block;margin-bottom:10px;color:var(--muted);'
            f'font:600 12px/1 var(--mono);letter-spacing:.08em;text-decoration:none">{label}</a>\n    ')


def write_html(path: Path, payload: dict, back_link: str | None = None):
    blob = json.dumps(payload, separators=(",", ":"), allow_nan=False, ensure_ascii=False).replace("</", "<\\/")
    title = f"{payload['race']['title']} {payload['race']['year']} replay"
    html = HTML.replace("__TITLE__", title.replace("&", "&amp;").replace("<", "&lt;")).replace("__DATA__", blob)
    if back_link:
        html = html.replace('<div class="eyebrow">', back_link_html(back_link) + '<div class="eyebrow">', 1)
    path.write_text(html, encoding="utf-8")


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description="Replay a race with a saved next-lap model and write an HTML page.")
    ap.add_argument("--key", type=int, help="OpenF1 session_key of the race")
    ap.add_argument("--year", type=int, help="season, with --event")
    ap.add_argument("--event", help='event name, e.g. "Abu Dhabi", "Qatar", "Las Vegas"')
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="predictor dir (contains predictor.json)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--from-dir", type=Path, help="existing raw dir (session.json + <year>/<key>/<endpoint>.json); no download")
    ap.add_argument("--refresh", action="store_true", help="re-download even if replay_cache has the race")
    ap.add_argument("--train-cutoff", help="override the model's latest training race date (YYYY-MM-DD)")
    ap.add_argument("--back-link", help='optional link shown above the title, e.g. "./" on a site with a replay index')
    a = ap.parse_args(argv)
    if a.from_dir is None and a.key is None and not (a.year and a.event):
        ap.error("give --key, or --year and --event, or --from-dir")
    if a.model.is_dir() and not (a.model / "predictor.json").exists() and (a.model / "next_lap" / "predictor.json").exists():
        a.model = a.model / "next_lap"
    if not (a.model / "predictor.json").exists():
        raise SystemExit(f"no predictor.json in {a.model}")

    if a.from_dir is not None:
        raw_dir = a.from_dir.resolve()
    else:
        key = a.key if a.key is not None else resolve_event(a.year, a.event)
        raw_dir = CACHE_DIR / str(key) / "raw"
        laps_files = list(raw_dir.glob(f"*/{key}/laps.json"))
        complete = ((raw_dir / "session.json").exists() and laps_files
                    and all(any(raw_dir.glob(f"*/{key}/{ep}.json")) for ep in data.ENDPOINTS))
        empty = bool(laps_files) and not json.loads(laps_files[0].read_text(encoding="utf-8"))
        if a.refresh or not complete or empty:  # an early, empty download is fetched again
            raw_dir = download(key, refresh=a.refresh or empty)
        else:
            log("using cached download", raw_dir.relative_to(HERE))
        a.key = key
    key, sess, rd, raw = load_raw(raw_dir, a.key)
    log(f"session {key}: {sess.get('circuit_short_name')} {str(sess.get('date_start'))[:10]}")

    race, fc, p, tol, ranges = predict_race(raw_dir, sess, raw, a.model)
    summary = metrics(fc)
    model_name = a.model.parent.name if a.model.name == "next_lap" else a.model.name
    cutoff, cutoff_desc = training_cutoff(a.model, a.train_cutoff)
    meta = json.loads((a.model / "predictor.json").read_text(encoding="utf-8"))
    names, names_note = driver_names(rd, key)
    payload = page_data(sess, race, fc, names, names_note, model_name, tol, ranges, summary, cutoff, cutoff_desc,
                        meta.get("training_races"), meeting_name(raw_dir, sess))

    a.out.mkdir(parents=True, exist_ok=True)
    pq = a.out / f"{key}_forecasts.parquet"
    fc[["driver", "lap", "actual", "forecast", "last_clean", "lo80", "hi80"]].to_parquet(pq, index=False)
    html = a.out / f"{key}.html"
    write_html(html, payload, a.back_link)
    log(json.dumps({"session_key": key, "model": model_name, "timing_tol_s": tol, **summary, "ranges": ranges,
                    "in_training": payload["in_training"], "train_cutoff": payload["model"]["cutoff"]}, indent=1))
    log("wrote", pq)
    log("wrote", html)


if __name__ == "__main__":
    main()
