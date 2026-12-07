"""Task B: next-lap forecast issued TOL seconds after the lap starts (default 1.0 s).

Why: under the inherited V3 contract the forecast cutoff is the target lap's `date_start` and a lap's
time counts as published at `date_start + lap_duration` of that lap. In the OpenF1 archive these two
instants (end of lap n-1, start of lap n) are the same line crossing but differ by +-1 ms of rounding, so
in ~50% of rows the lap that just finished is treated as unpublished and the forecast silently becomes a
two-laps-ahead forecast. Task B moves the cutoff for LAP-FEED data (own laps, other cars' laps, sector
times, speed traps, per-lap car-telemetry summaries) to lap start + TOL. Everything else keeps the
original, earlier cutoff (race-control messages, intervals, weather: conservative). The target is still
the full duration of the lap that started TOL seconds earlier; no information from inside that lap is
used (no feature reads the current lap; car-telemetry summaries are of completed laps only).

Implementation: identical feature code, run on a copy of the lap archive in which `available_at` and
`lap_end_time` are moved TOL seconds earlier. That is exactly equivalent to comparing publication times
with (cutoff + TOL) everywhere a lap-feed publication time is compared with a cutoff.

Task A (the original) is untouched: frozen recipes V4..V10C and their late-2026 scores keep the
original timing. Task B results are reported separately, with their own baselines under Task B timing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402

TOL = 1.0


def taskb_path(path: Path, tol: float = TOL) -> Path:
    """Write (once) the Task-B copy of a lap archive and return its path."""
    path = Path(path)
    out = L.CACHE / "taskb" / f"{path.parent.name}_tol{tol:g}_laps.parquet"
    if out.exists() and out.stat().st_mtime >= path.stat().st_mtime:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(path)
    shift = pd.to_timedelta(tol, unit="s")
    for c in ["available_at", "lap_end_time"]:
        raw[c] = pd.to_datetime(raw[c], utc=True, errors="coerce") - shift
    raw.to_parquet(out, index=False)
    return out


def build(path: Path, name: str, tol: float = TOL, telemetry: bool = True) -> pd.DataFrame:
    """V10 (or V9) features under Task B timing; caches under a distinct name."""
    import v9
    import v10
    p = taskb_path(path, tol)
    tag = f"{name}_B{tol:g}"
    return v10.build_v10(p, tag) if telemetry else v9.build_v9(p, tag)
