"""Train deployable models on ALL 90 races (2023-2026) for a frozen recipe.

    python v4/train_production.py v4/frozen_recipe_v5.json v4/dev_v5/<dev_config>.parquet v4/models/v5

Outputs <out>/next_lap (3-seed predictor + range calibration from walk-forward residuals)
and <out>/stint (direct 1-10 lap model). Then use predictor.V4Predictor.load(...).
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictor as P  # noqa: E402
import v4lib as L  # noqa: E402

recipe_path, calib_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
WITH_LATE = "--with-late" in sys.argv  # also train on officially scored late-2026 races
recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
raws = [pd.read_parquet(L.ORIGINAL), pd.read_parquet(L.EXTERNAL)]
calib = pd.read_parquet(calib_path)
if "prediction" not in calib:
    calib = calib.rename(columns={"v4_walkforward": "prediction"})
calib = calib[["row_id", "target_lap_time", "prediction"]]
late_races = []
if WITH_LATE:
    # only races already scored once by this recipe (their walk-forward predictions feed the ranges)
    import os  # env overrides exist only to test this path on preview data; production uses the defaults
    pred_dir = Path(os.environ.get("PITWALL_LATE_PRED_DIR", Path(__file__).resolve().parent / "late2026" / recipe_path.stem))
    late_laps = Path(os.environ.get("PITWALL_LATE_LAPS", L.ROOT / "artifacts/datasets/season-2026-late-v3/laps.parquet"))
    scored = sorted(pred_dir.glob("*_predictions.parquet"))
    if scored:
        late_pred = pd.concat([pd.read_parquet(p) for p in scored], ignore_index=True)
        late_races = sorted(int(k) for k in late_pred.session_key.unique())
        late_raw = pd.read_parquet(late_laps)
        raws.append(late_raw.loc[late_raw.session_key.astype(int).isin(late_races)])
        calib = pd.concat([calib, late_pred[["row_id", "target_lap_time", "prediction"]]], ignore_index=True)
calib_feat = pd.concat([P.features_from_raw(r) for r in raws], ignore_index=True)
p = P.V4Predictor.train(raws, recipe, out / "next_lap", calibration_predictions=calib[["row_id", "target_lap_time", "prediction"]],
                        calibration_features=calib_feat)
print("next-lap models:", len(p.models), "calibration n:", p.calibration.get("n"))
# stint model: exactly the development-validated settings (l2 10; the dev run labelled "l2_3" used l2 10)
hcfg = {**recipe["config"], "iterations": 600, "learning_rate": .05, "l2": 10.0}
# race-control (V9) features were validated for the next lap only; the stint model keeps the V8 feature set
import v9  # noqa: E402
hcfg["extra_numeric"] = [c for c in hcfg.get("extra_numeric", []) if c not in v9.RC_FEATURES]
P.V4Predictor.train_horizon(raws, hcfg, out / "stint")
(out / "SOURCE.json").write_text(json.dumps({"recipe": str(recipe_path), "calibration_predictions": str(calib_path),
                                             "races": 90 + len(late_races), "late_2026_races": late_races}, indent=2), encoding="utf-8")
print("done", out)
