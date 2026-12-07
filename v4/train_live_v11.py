"""Train a LIVE-capable next-lap model: Task B timing (use with --cutoff-tol 1), 2018-2022 history (FastF1),
2026 VSC-wording fix, V9 features (no car telemetry: the live feed path has none yet), CatBoost x3 seeds.
Config = frozen V10C-B config without the telemetry columns. NOT a registered test recipe; an opt-in model
for live_runner (--model v4/models/v11_live --cutoff-tol 1). Production default stays models/v9e3.

Training races: 2018-2022 (FastF1) + 2023-2025 + 2026 (fixed) + late 2026 already available locally
(Las Vegas official; Qatar from the unofficial preview download, fixed).
Ranges: calibrated on the walk-forward residuals of the same setup (dev_v5/vscfix_extra_notel_cb_v10.parquet).

    python v4/train_live_v11.py v4/models/v11_live
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import v6  # noqa: E402
import v10  # noqa: E402
import predictor as P  # noqa: E402
import parser_shim  # noqa: E402
import taskb  # noqa: E402
import vscfix_data as F  # noqa: E402
sys.path.insert(0, str(L.ROOT / "src"))
from pitwall_bench import data  # noqa: E402

out = Path(sys.argv[1])
F.patch_modules()
FF = L.ROOT / "artifacts/datasets/fastf1-v11"
QRAW = HERE / "preview" / "11428" / "raw"
v6.RAW_DIRS.extend([FF / "raw", QRAW])


def shifted(frame: pd.DataFrame, tol: float = 1.0) -> pd.DataFrame:
    f = frame.copy()
    for c in ["available_at", "lap_end_time"]:
        f[c] = pd.to_datetime(f[c], utc=True, errors="coerce") - pd.to_timedelta(tol, unit="s")
    return f


raws = [pd.read_parquet(taskb.taskb_path(L.ORIGINAL)), pd.read_parquet(taskb.taskb_path(F.EXTERNAL_FIXED)),
        pd.read_parquet(taskb.taskb_path(F.late_fixed()))]
qd = QRAW / "2026" / "11428"
if qd.exists() and not raws[2].session_key.eq(11428).any():  # preview copy only until the official one exists
    sess = json.loads((QRAW / "session.json").read_text(encoding="utf-8"))
    sess = sess[0] if isinstance(sess, list) else sess
    q = data.normalize_session(sess, parser_shim.fix_raw(
        {ep: json.loads((qd / f"{ep}.json").read_text(encoding="utf-8")) for ep in data.ENDPOINTS}))
    raws.append(shifted(q))
hist = pd.read_parquet(taskb.taskb_path(FF / "laps.parquet"))
raws += [g for _, g in hist.groupby(hist.session_key.astype(int) // 1000)]  # one frame per season (memory)
base = json.loads((HERE / "frozen_recipe_v10c_b.json").read_text(encoding="utf-8"))
cfg = {**base["config"], "extra_numeric": [c for c in base["config"]["extra_numeric"] if c not in v10.TEL10_FEATURES]}
recipe = {"name": "v11_live", "config": cfg, "seeds": base["seeds"], "timing": {"tol_seconds": 1.0},
          "note": "Task B + 2018-2022 history + VSC fix, no telemetry; use with cutoff_tol 1"}
calib_file = HERE / "dev_v5" / "vscfix_extra_notel_cb_v10.parquet"
dec = HERE / "dev_v5" / "live2800_vs_live1400.json"  # notel 2800 vs notel 1400, same rows (RUN_LOG 2026-12-05)
if dec.exists() and json.loads(dec.read_text(encoding="utf-8")).get("adopt"):
    # pre-registered check (RUN_LOG 2026-12-05): 2800 iterations adopted for the live model too
    recipe["config"]["iterations"] = 2800
    calib_file = HERE / "dev_v5" / "vscfix_extra_notel_iterations2800_cb_v10.parquet"
print("iterations", recipe["config"]["iterations"], "calibration", calib_file.name, flush=True)
calib = pd.read_parquet(calib_file)[["row_id", "target_lap_time", "prediction"]]
calib_feat = pd.concat([P.features_from_raw(r) for r in raws[:2]], ignore_index=True)
p = P.V4Predictor.train(raws, recipe, out / "next_lap", calibration_predictions=calib, calibration_features=calib_feat)
print("next-lap models:", len(p.models), "calibration n:", p.calibration.get("n"))
(out / "SOURCE.json").write_text(json.dumps({
    "recipe": recipe, "training": "2018-2022 FastF1 + 2023-2025 + 2026 fixed + Las Vegas (official) + Qatar (preview, fixed)",
    "calibration_predictions": calib_file.name, "use": "live_runner default model (timing from the recipe)",
    "late_2026_races": sorted(int(k) for k in raws[2].session_key.unique())},
    indent=2), encoding="utf-8")
print("done", out)
