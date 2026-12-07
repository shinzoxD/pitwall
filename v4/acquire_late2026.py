"""Fetch 2026 races finished after the reserved 20-race corpus (Las Vegas, Qatar, Abu Dhabi).

Same rules as the V3 2026 corpus: public historical OpenF1 only, 2 s pacing, a race is
eligible only if it ended more than 48 h before this run, normalized with the unchanged V3
parser (`pitwall_bench.data.normalize_session`, sha 12fb1fed...). Raw responses are cached
with checksums. Output: artifacts/datasets/season-2026-late-v3/laps.parquet (+ manifest).
Re-running adds newly eligible races; already-normalized races are kept byte-identical.

    python v4/acquire_late2026.py            # fetch whatever is eligible now
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pitwall_bench import data  # noqa: E402

V3_PARSER_SHA = "12fb1fed18fd8191263f79e755f6bffb6baa1776cb7ce671498ca4a49ef0bd65"
TARGET = ROOT / "artifacts/datasets/season-2026-late-v3"
RESERVED = ROOT / "artifacts/datasets/season-2026-external-v3/laps.parquet"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if sha(ROOT / "src/pitwall_bench/data.py") != V3_PARSER_SHA:
        raise SystemExit("Parser source differs from the V3 parser; refusing to normalize")
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=48)
    TARGET.mkdir(parents=True, exist_ok=True)
    client = data.OpenF1Client(TARGET, min_interval=2.0, retries=5, timeout=45.0)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    listing = client.fetch("sessions", {"year": 2026, "session_name": "Race"}, f"sessions_2026_{stamp}.json")
    known = set(pd.read_parquet(RESERVED, columns=["session_key"]).session_key.astype(int))
    existing = TARGET / "laps.parquet"
    done = set(pd.read_parquet(existing, columns=["session_key"]).session_key.astype(int)) if existing.exists() else set()
    eligible, skipped = [], []
    for s in sorted(listing, key=lambda x: x.get("date_start", "")):
        key = int(s["session_key"])
        end = pd.to_datetime(s.get("date_end"), utc=True, errors="coerce")
        why = ("in_reserved_20" if key in known else "already_normalized" if key in done
               else "cancelled" if s.get("is_cancelled") in (True, "true", 1)
               else "not_older_than_48h" if pd.isna(end) or not end < cutoff else None)
        (skipped if why else eligible).append({**s, "_reason": why} if why else s)
    print(json.dumps({"now_utc": now.isoformat(), "cutoff_utc": cutoff.isoformat(), "eligible": [
        (s["session_key"], s.get("circuit_short_name")) for s in eligible],
        "waiting": [(s["session_key"], s.get("circuit_short_name")) for s in skipped
                    if s["_reason"] == "not_older_than_48h"]}, indent=1))
    if not eligible:
        return
    frames = [pd.read_parquet(existing)] if existing.exists() else []
    for s in eligible:
        key = int(s["session_key"])
        raw = {ep: client.fetch(ep, {"session_key": key}, f"2026/{key}/{ep}.json") for ep in data.ENDPOINTS}
        frame = data.normalize_session(s, raw)
        if frame.empty:
            raise ValueError(f"No normalized laps for {key}")
        frames.append(frame)
        print(json.dumps({"normalized": key, "circuit": s.get("circuit_short_name"), "rows": len(frame)}), flush=True)
    out = pd.concat(frames, ignore_index=True).sort_values(["session_key", "driver_number", "lap_number"])
    if out.duplicated(["session_key", "driver_number", "lap_number"]).any():
        raise ValueError("Duplicate lap keys")
    out.to_parquet(existing, index=False)
    manifest = {"updated_utc": now.isoformat(), "parser_sha256": V3_PARSER_SHA, "dataset_sha256": sha(existing),
                "sessions": sorted(int(k) for k in out.session_key.unique()), "rows": len(out),
                "sources": client.records, "role": "untouched temporal test for the frozen V4/V5 recipe"}
    (TARGET / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
