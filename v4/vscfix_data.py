"""Shim-fixed (parser_shim.py) copies of the 2026 datasets, built from the same raw files with the unchanged
V3 parser. The released/official datasets are never modified.

    late_fixed()   -> artifacts/datasets/season-2026-late-v3fix/laps.parquet (rebuilt when the official late
                      file changes; refuses if re-normalising WITHOUT the shim does not reproduce it exactly)
    EXTERNAL_FIXED -> artifacts/datasets/season-2026-external-v3fix/laps.parquet (build_vscfix.py)
    patch_modules() -> v9 race-control messages fixed + feature caches of the fixed data under new names
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import parser_shim  # noqa: E402
sys.path.insert(0, str(L.ROOT / "src"))
from pitwall_bench import data  # noqa: E402

LATE = L.ROOT / "artifacts/datasets/season-2026-late-v3/laps.parquet"
LATE_RAW = L.ROOT / "artifacts/datasets/season-2026-late-v3/raw"
LATE_FIXED = L.ROOT / "artifacts/datasets/season-2026-late-v3fix/laps.parquet"
EXTERNAL_FIXED = L.ROOT / "artifacts/datasets/season-2026-external-v3fix/laps.parquet"


def _sessions() -> dict[int, dict]:
    out = {}
    for f in sorted(LATE_RAW.glob("sessions_2026_*.json")):
        if f.name.endswith(".meta.json"):
            continue
        for s in json.loads(f.read_text(encoding="utf-8")):
            out[int(s["session_key"])] = s
    return out


def late_fixed() -> Path:
    src_sha = hashlib.sha256(LATE.read_bytes()).hexdigest()
    stamp = LATE_FIXED.parent / "source_sha256.txt"
    if LATE_FIXED.exists() and stamp.exists() and stamp.read_text().strip() == src_sha:
        return LATE_FIXED
    official = pd.read_parquet(LATE)
    sessions = _sessions()
    plain, fixed = [], []
    for key in sorted(official.session_key.unique()):
        d = LATE_RAW / "2026" / str(int(key))
        raw = {ep: json.loads((d / f"{ep}.json").read_text(encoding="utf-8")) for ep in data.ENDPOINTS}
        plain.append(data.normalize_session(sessions[int(key)], raw))
        fixed.append(data.normalize_session(sessions[int(key)], parser_shim.fix_raw(raw)))
    k = ["session_key", "driver_number", "lap_number"]
    a = official.sort_values(k).reset_index(drop=True)
    b = pd.concat(plain, ignore_index=True).sort_values(k).reset_index(drop=True)[a.columns]
    for c in ["lap_duration", "is_clean_target", "is_neutralized", "compound", "tyre_age"]:
        same = (a[c].astype(str) == b[c].astype(str)) | (a[c].isna() & b[c].isna()) if len(a) == len(b) else None
        if same is None or not same.all():
            raise SystemExit(f"re-normalising the late races does not reproduce the official file ({c}); refusing")
    LATE_FIXED.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(fixed, ignore_index=True).sort_values(k)[a.columns].to_parquet(LATE_FIXED, index=False)
    stamp.write_text(src_sha)
    return LATE_FIXED


def patch_modules():
    """Fixed race-control messages for V9 features; fixed data never reuses caches of the unfixed data."""
    import v9
    import v10
    if getattr(v9, "_vscfix_patched", False):
        return
    orig_rc, orig_b9, orig_b10 = v9.race_control, v9.build_v9, v10.build_v10
    v9.race_control = lambda keys: {k: parser_shim.fix_messages(v) for k, v in orig_rc(keys).items()}

    def rename(name: str) -> str:
        return name.replace("external2026", "external2026fix", 1) if name.startswith("external2026") and \
            not name.startswith("external2026fix") else name

    v9.build_v9 = lambda path, name: orig_b9(path, rename(name))
    v10.build_v10 = lambda path, name: orig_b10(path, rename(name))
    v9._vscfix_patched = True
