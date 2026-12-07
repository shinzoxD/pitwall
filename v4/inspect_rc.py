import json
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[1]
f = sorted((root / "data/raw/2024").glob("*/race_control.json"))[3]
rc = json.loads(f.read_text(encoding="utf-8"))
print(f, len(rc))
print(rc[0].keys())
print(Counter((m.get("category"), m.get("flag"), m.get("scope")) for m in rc).most_common(25))
for m in rc[:40]:
    print(m.get("date"), m.get("lap_number"), m.get("category"), m.get("flag"), m.get("scope"), m.get("sector"), m.get("driver_number"), str(m.get("message"))[:70])
f26 = sorted((root / "artifacts/datasets/season-2026-external/raw").glob("*/race_control.json"))
print(len(f26))
if f26:
    rc = json.loads(f26[2].read_text(encoding="utf-8"))
    print(Counter((m.get("category"), m.get("flag"), m.get("scope")) for m in rc).most_common(25))
