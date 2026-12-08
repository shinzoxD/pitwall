"""UNOFFICIAL early look: the saved production models on a late-2026 race from the preview download
(v4/preview/<key>/, VSC-wording shim applied). Never counted; official scores come from score_new_races.ps1.

Each model is used exactly as saved (trained before the race), with the timing stored in its recipe
(v11_live: Task B, lap start + 1 s; v9e3: lap start). Each is compared with "repeat last clean lap" on its
own target rows. Writes v4/live_preview/<key>.json.

    python v4/preview_live_models.py 11436 v4/models/v11_live v4/models/v9e3
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import v6  # noqa: E402
import predictor as P  # noqa: E402
import parser_shim  # noqa: E402
import vscfix_data as F  # noqa: E402
sys.path.insert(0, str(L.ROOT / "src"))
from pitwall_bench import data  # noqa: E402

key = int(sys.argv[1])
raw_dir = HERE / "preview" / str(key) / "raw"
sess = json.loads((raw_dir / "session.json").read_text(encoding="utf-8"))
sess = sess[0] if isinstance(sess, list) else sess
rd = raw_dir / "2026" / str(key)
raw_json = parser_shim.fix_raw({ep: json.loads((rd / f"{ep}.json").read_text(encoding="utf-8")) for ep in data.ENDPOINTS})
race = data.normalize_session(sess, raw_json)
rc = {key: raw_json["race_control"]}
F.patch_modules()
v6.RAW_DIRS.append(raw_dir)
print("clean targets (fixed):", int(race.is_clean_target.fillna(False).sum()), flush=True)

res = {"race": key, "circuit": sess.get("circuit_short_name"), "note": "UNOFFICIAL preview, VSC shim", "models": {}}
for mdir in sys.argv[2:]:
    p = P.V4Predictor.load(mdir)
    tol = float(p.recipe.get("timing", {}).get("tol_seconds", 0.0))
    frame = race.copy()
    for c in ["available_at", "lap_end_time"]:
        frame[c] = pd.to_datetime(frame[c], utc=True, errors="coerce") - pd.to_timedelta(tol, unit="s")
    feat = P.features_from_raw(frame, rc)
    elig = feat.loc[feat.target_eligible].copy()
    pred = p.predict_features(elig)
    y = elig.target_lap_time.to_numpy(float)
    last = L.REFERENCES["last_clean"](elig)
    ok = np.isfinite(y) & np.isfinite(pred) & np.isfinite(np.asarray(last, float))
    m = {"timing_tol_s": tol, "targets": int(ok.sum()),
         "mae": float(np.abs(y[ok] - pred[ok]).mean()),
         "mae_last_clean": float(np.abs(y[ok] - np.asarray(last, float)[ok]).mean()),
         "within_half_s": float((np.abs(y[ok] - pred[ok]) <= 0.5).mean())}
    name = Path(mdir).parent.name if Path(mdir).name == "next_lap" else Path(mdir).name
    res["models"][name] = m
    print(name, json.dumps(m), flush=True)
out = HERE / "live_preview" / f"{key}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=2), encoding="utf-8")
print("wrote", out)
