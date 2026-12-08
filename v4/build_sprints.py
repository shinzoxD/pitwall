"""Extra training dataset: F1 SPRINT races 2023-2026 from OpenF1 -> artifacts/datasets/sprints-v12/.

Same pipeline as the 2026 datasets: OpenF1Client (cached, resumable: files already on disk with a valid
.meta.json are not downloaded again), parser_shim.fix_raw (2026 'VSC ENDING' wording), the unchanged V3
parser data.normalize_session (SHA-checked), same columns/dtypes as season-2026-external-v3fix/laps.parquet.

Selection: OpenF1 sessions with session_name exactly "Sprint" (not "Sprint Qualifying" / "Sprint Shootout"),
years 2023-2026, not cancelled, already finished, and date_start before 2026-12-01 UTC (hard cut-off: no
late-2026 session is ever downloaded).

Layout (read by v6.raw_lap_values / v9.race_control through v6.RAW_DIRS):
    sprints-v12/raw/sessions_all_<year>.json       OpenF1 session listings
    sprints-v12/raw/<year>/<session_key>/<endpoint>.json (+ .meta.json), session.json
    sprints-v12/laps.parquet, manifest.json, README.md

    python v4/build_sprints.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import parser_shim  # noqa: E402
sys.path.insert(0, str(L.ROOT / "src"))
from pitwall_bench import data  # noqa: E402

V3_PARSER_SHA = "12fb1fed18fd8191263f79e755f6bffb6baa1776cb7ce671498ca4a49ef0bd65"
YEARS = (2023, 2024, 2025, 2026)
CUTOFF = pd.Timestamp("2026-12-01", tz="UTC")  # never download a session starting on/after this
OUT = L.ROOT / "artifacts/datasets/sprints-v12"
REF = L.ROOT / "artifacts/datasets/season-2026-external-v3fix/laps.parquet"
EXISTING = {  # datasets whose session keys must not overlap with the sprints
    "quality-v3 (v4lib.ORIGINAL)": L.ORIGINAL,
    "season-2026-external-v3fix": REF,
    "season-2026-external-v3": L.EXTERNAL,
    "fastf1-v11": L.ROOT / "artifacts/datasets/fastf1-v11/laps.parquet",
    "season-2026-late-v3": L.ROOT / "artifacts/datasets/season-2026-late-v3/laps.parquet",
    "season-2026-late-v3fix": L.ROOT / "artifacts/datasets/season-2026-late-v3fix/laps.parquet",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_sprints(client: data.OpenF1Client) -> tuple[list[dict], dict]:
    now = pd.Timestamp.now(tz="UTC")
    chosen, names = [], {}
    for year in YEARS:
        listing = client.fetch("sessions", {"year": year}, f"sessions_all_{year}.json")
        names[year] = sorted({str(s.get("session_name")) for s in listing})
        for s in listing:
            if s.get("session_name") != "Sprint" or s.get("is_cancelled"):
                continue
            start = pd.Timestamp(s["date_start"]).tz_convert("UTC")
            end = pd.Timestamp(s.get("date_end") or s["date_start"]).tz_convert("UTC")
            if start >= CUTOFF or end > now:
                print(f"skip {s['session_key']} {s.get('circuit_short_name')} {start} (cut-off / not finished)")
                continue
            chosen.append(s)
    chosen.sort(key=lambda s: s["date_start"])
    return chosen, names


def main() -> int:
    if sha256(L.ROOT / "src/pitwall_bench/data.py") != V3_PARSER_SHA:
        raise SystemExit("Parser differs from V3; refusing")
    OUT.mkdir(parents=True, exist_ok=True)
    client = data.OpenF1Client(OUT, min_interval=2.0, retries=5, timeout=45.0)
    try:
        sessions, names = select_sprints(client)
    except (urllib.error.HTTPError, RuntimeError) as e:
        raise SystemExit(f"session listing failed ({e}); stopping, re-run later to resume")
    print("session names seen:", json.dumps({str(k): v for k, v in names.items()}), flush=True)
    print(f"{len(sessions)} sprint sessions selected", flush=True)

    keys = {int(s["session_key"]) for s in sessions}
    overlaps = {}
    for label, path in EXISTING.items():
        if path.exists():
            hit = sorted(keys & set(pd.read_parquet(path, columns=["session_key"]).session_key.astype(int)))
            overlaps[label] = hit
            if hit:
                raise SystemExit(f"session keys overlap with {label}: {hit}")

    ref = pd.read_parquet(REF)
    frames, entries, failures = [], [], []
    for i, s in enumerate(sessions, 1):
        key, year = int(s["session_key"]), int(s["year"])
        label = f"[{i}/{len(sessions)}] {year} {s.get('circuit_short_name')} {key}"
        try:
            raw = {ep: client.fetch(ep, {"session_key": key}, f"{year}/{key}/{ep}.json") for ep in data.ENDPOINTS}
        except urllib.error.HTTPError as e:  # 401/403 etc. are not retried by the client
            failures.append({"session_key": key, "error": f"HTTP{e.code}"})
            print(label, f"HTTP{e.code}: stopping (re-run later to resume)", flush=True)
            break
        except RuntimeError as e:  # retries exhausted (429/5xx/timeouts): back off, do not hammer
            failures.append({"session_key": key, "error": str(e)})
            print(label, f"{e}: stopping (re-run later to resume)", flush=True)
            break
        sess_file = OUT / "raw" / str(year) / str(key) / "session.json"
        if not sess_file.exists():
            sess_file.write_text(json.dumps(s, indent=2), encoding="utf-8")
        fixed = parser_shim.fix_raw(raw)
        rewrites = sum(a.get("message") != b.get("message") for a, b in zip(raw["race_control"], fixed["race_control"]))
        frame = data.normalize_session(s, fixed)
        if frame.empty:
            failures.append({"session_key": key, "error": "no lap rows"})
            print(label, "no lap rows", flush=True)
            continue
        clean = int(frame.is_clean_target.fillna(False).sum())
        print(label, {ep: len(v) for ep, v in raw.items()}, "laps", len(frame), "clean", clean,
              "shim rewrites", rewrites, flush=True)
        frames.append(frame)
        entries.append({"session_key": key, "year": year, "meeting_key": s.get("meeting_key"),
                        "date_start": s["date_start"], "country_name": s.get("country_name"),
                        "circuit_short_name": s.get("circuit_short_name"), "location": s.get("location"),
                        "rows": len(frame), "clean_targets": clean, "drivers": int(frame.driver_number.nunique()),
                        "max_lap": int(frame.lap_number.max()), "shim_rewrites": int(rewrites)})
    if not frames:
        raise SystemExit("nothing normalised")

    laps = pd.concat(frames, ignore_index=True)
    missing = [c for c in ref.columns if c not in laps.columns]
    if missing:
        raise SystemExit(f"columns missing vs reference: {missing}")
    laps = laps[ref.columns]
    for c in ref.columns:
        if laps[c].dtype != ref[c].dtype:
            laps[c] = laps[c].astype(ref[c].dtype)
    bad = [c for c in ref.columns if laps[c].dtype != ref[c].dtype]
    if bad:
        raise SystemExit(f"dtype mismatch vs reference: {bad}")
    if laps.duplicated(["session_key", "driver_number", "lap_number"]).any():
        raise SystemExit("duplicate session/driver/lap rows")
    laps = laps.sort_values(["session_date", "session_key", "driver_number", "lap_number"]).reset_index(drop=True)
    tmp = OUT / "laps.parquet.tmp"
    laps.to_parquet(tmp, index=False)
    tmp.replace(OUT / "laps.parquet")

    per_season = {}
    for e in entries:
        p = per_season.setdefault(str(e["year"]), {"sprints": 0, "rows": 0, "clean_targets": 0})
        p["sprints"] += 1
        p["rows"] += e["rows"]
        p["clean_targets"] += e["clean_targets"]
    manifest = {
        "dataset": "sprints-v12", "built_utc": datetime.now(timezone.utc).isoformat(),
        "builder": "v4/build_sprints.py", "builder_sha256": sha256(Path(__file__)),
        "parser": "src/pitwall_bench/data.py", "parser_sha256": V3_PARSER_SHA,
        "shim": "v4/parser_shim.py", "shim_sha256": sha256(HERE / "parser_shim.py"),
        "selection": "OpenF1 sessions, session_name == 'Sprint', years 2023-2026, not cancelled, finished, "
                     "date_start < 2026-12-01T00:00Z",
        "session_names_seen": {str(k): v for k, v in names.items()},
        "laps_sha256": sha256(OUT / "laps.parquet"), "rows": len(laps),
        "sessions": len(entries), "clean_targets": int(laps.is_clean_target.sum()),
        "per_season": per_season, "overlap_check": overlaps, "failures": failures,
        "complete": not failures and len(entries) == len(sessions),
        "selected_session_keys": sorted(keys), "races": entries,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT / "README.md").write_text(
        "F1 Sprint races 2023-2026 (OpenF1), built by v4/build_sprints.py: unchanged V3 parser with\n"
        "v4/parser_shim.py applied to race_control. Same columns/dtypes as season-2026-external-v3fix.\n"
        "Extra training data only (never an evaluation set). No car_data (v10 telemetry features are NaN).\n",
        encoding="utf-8")
    print(json.dumps({"per_season": per_season, "failures": failures, "complete": manifest["complete"]}, indent=1))
    return 0 if manifest["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
