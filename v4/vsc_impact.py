"""How many clean target laps does the VSC-wording shim recover? Re-normalises every 2026 race from its raw
files with the unchanged V3 parser, with and without parser_shim.fix_raw.

    python v4/vsc_impact.py
"""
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

DIRS = [L.ROOT / "artifacts/datasets/season-2026-external/raw", L.ROOT / "artifacts/datasets/season-2026-late-v3/raw",
        HERE / "preview" / "11428" / "raw"]
rows = []
for base in DIRS:
    for d in sorted(base.glob("2026/*")):
        if not (d / "race_control.json").exists():
            continue
        sess_f = next((p for p in [d / "session.json", base / "sessions_2026.json", base / "session.json",
                                                base / "sessions.json", base.parent / "session.json"] if p.exists()), None)
        raw = {ep: json.loads((d / f"{ep}.json").read_text(encoding="utf-8")) for ep in data.ENDPOINTS}
        sess = json.loads(sess_f.read_text(encoding="utf-8")) if sess_f else None
        if isinstance(sess, list):
            sess = next((s for s in sess if int(s.get("session_key", -1)) == int(d.name)), sess[0])
        if sess is None:
            print("no session meta for", d)
            continue
        a = data.normalize_session(sess, raw)
        b = data.normalize_session(sess, parser_shim.fix_raw(raw))
        rows.append({"session_key": int(d.name), "laps": len(a), "clean_v3": int(a.is_clean_target.fillna(False).sum()),
                     "clean_fixed": int(b.is_clean_target.fillna(False).sum()),
                     "neutral_v3": round(float(a.is_neutralized.astype(float).mean()), 3),
                     "neutral_fixed": round(float(b.is_neutralized.astype(float).mean()), 3)})
t = pd.DataFrame(rows).drop_duplicates("session_key")
t["gain"] = t.clean_fixed - t.clean_v3
print(t.to_string(index=False))
print("total clean v3", t.clean_v3.sum(), "fixed", t.clean_fixed.sum(), "races changed", int((t.gain != 0).sum()))
