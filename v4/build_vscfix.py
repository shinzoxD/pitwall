"""Rebuild the 2026 external dataset with the VSC-wording shim (parser_shim.py) -> new folder
artifacts/datasets/season-2026-external-v3fix/laps.parquet. The original v3 dataset is not touched.

First re-normalises every race WITHOUT the shim and checks that this reproduces the released v3 file
exactly (same rows, same labels), so the shim is the only difference.

    python v4/build_vscfix.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import parser_shim  # noqa: E402
sys.path.insert(0, str(L.ROOT / "src"))
from pitwall_bench import data  # noqa: E402

RAW = L.ROOT / "artifacts/datasets/season-2026-external/raw"
OUT = L.ROOT / "artifacts/datasets/season-2026-external-v3fix"

released = pd.read_parquet(L.EXTERNAL)
sessions = {int(s["session_key"]): s for s in json.loads((RAW / "sessions_2026.json").read_text(encoding="utf-8"))}
plain, fixed = [], []
for key in sorted(released.session_key.unique()):
    d = RAW / "2026" / str(int(key))
    raw = {ep: json.loads((d / f"{ep}.json").read_text(encoding="utf-8")) for ep in data.ENDPOINTS}
    plain.append(data.normalize_session(sessions[int(key)], raw))
    fixed.append(data.normalize_session(sessions[int(key)], parser_shim.fix_raw(raw)))
plain = pd.concat(plain, ignore_index=True)
fixed = pd.concat(fixed, ignore_index=True)

k = ["session_key", "driver_number", "lap_number"]
a = released.sort_values(k).reset_index(drop=True)
b = plain.sort_values(k).reset_index(drop=True)[a.columns]
same_rows = len(a) == len(b) and (a[k].to_numpy() == b[k].to_numpy()).all()
diffs = {}
for c in ["lap_duration", "is_clean_target", "is_neutralized", "is_pit_in_lap", "is_pit_out_lap", "compound", "tyre_age"]:
    x, y = a[c], b[c]
    diffs[c] = int((~((x.astype(str) == y.astype(str)) | (x.isna() & y.isna()))).sum())
print("reproduces released v3:", same_rows, diffs)
if not same_rows or any(diffs.values()):
    raise SystemExit("re-normalisation does not reproduce the released dataset; not writing the fixed version")
OUT.mkdir(parents=True, exist_ok=True)
fixed = fixed[released.columns]
fixed.to_parquet(OUT / "laps.parquet", index=False)
(OUT / "README.md").write_text(
    "Same raw files and unchanged V3 parser as season-2026-external-v3, with v4/parser_shim.py applied to\n"
    "race_control ('VSC ENDING' -> 'VIRTUAL SAFETY CAR ENDING'). Built by v4/build_vscfix.py.\n", encoding="utf-8")
print("clean targets v3", int(a.is_clean_target.fillna(False).sum()), "-> fixed", int(fixed.is_clean_target.fillna(False).sum()))
