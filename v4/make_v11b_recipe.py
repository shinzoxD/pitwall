"""Write frozen_recipe_v11b.json (once): Task B + 2018-2022 history + VSC fix, V10C-B model shape.
Iterations follow the pre-registered tuning check (dev_v5/vscfix_extra_iterations2800_decide.json).

    python v4/make_v11b_recipe.py
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
out = HERE / "frozen_recipe_v11b.json"
if out.exists():
    raise SystemExit("frozen_recipe_v11b.json already exists; never rewritten")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
base = json.loads((HERE / "frozen_recipe_v10c_b.json").read_text(encoding="utf-8"))
d1400 = json.loads((HERE / "dev_v5" / "vscfix_extra_decide.json").read_text(encoding="utf-8"))
d2800 = json.loads((HERE / "dev_v5" / "vscfix_extra_iterations2800_decide.json").read_text(encoding="utf-8"))
use2800 = bool(d2800.get("adopt_override"))
cfg = {**base["config"], "iterations": 2800 if use2800 else base["config"]["iterations"]}
chosen = d2800 if use2800 else d1400
recipe = {
    "status": f"FROZEN {datetime.now():%Y-%m-%d %H:%M} local, before any Abu Dhabi 2026 (11436) data exists",
    "task": base["task"],
    "changes_vs_v10c_b": [
        "training history adds 2018-2022 races from F1's timing archive via FastF1 (fastf1_adapter.py, "
        "v11_dataset.py; own regulation-era counter; car telemetry missing for them)",
        "2026 races normalised with parser_shim.py ('VSC ENDING' ends a VSC; the V3 parser alone keeps every "
        "lap after a 2026 VSC neutralised); race-control features read shim-fixed messages",
        f"iterations {cfg['iterations']} (pre-registered check: 2800 adopted only if its interval vs 1400 < 0; "
        f"result: {'adopted' if use2800 else 'not adopted'})"],
    "timing": base["timing"],
    "selected_by": "48-race dev walk-forward, seed 17, same 33,614 rows as the Task B CatBoost run; rules registered in RUN_LOG before each run",
    "dev_result": {"same_rows_mae": chosen["new_mae"], "task_b_cb_same_rows": chosen["orig_mae"], "ci_vs_task_b_cb": chosen["ci"],
                   "y2026_same_rows": chosen["mae_2026_new"], "all_fixed_2026_targets": chosen["all_2026_targets"],
                   "all_fixed_2026_mae": chosen["all_2026_mae"], "all_fixed_2026_last_clean": chosen["all_2026_last_clean"],
                   "iterations_check": d2800.get("vs_no_override")},
    "data": {"extra_history_sha256": sha(ROOT / "artifacts/datasets/fastf1-v11/laps.parquet"),
             "external_fixed_sha256": sha(ROOT / "artifacts/datasets/season-2026-external-v3fix/laps.parquet"),
             "parser_shim_sha256": sha(HERE / "parser_shim.py")},
    "exclude_late_races": [11420, 11428],
    "exclude_reason": "Las Vegas and Qatar 2026 were seen (scored / previewed) before this recipe was chosen",
    "late_race_requirement": base["late_race_requirement"].replace("score_late2026_taskb.py", "score_late2026_v11.py"),
    "config": cfg,
    "seeds": base["seeds"],
    "untouched_test": "Abu Dhabi 2026 only (score_late2026_v11.py -> v4/late2026_v11/). One race: descriptive. "
                      "Compared on the same laps with V10C-B and the Task-A recipes (secondary, shim-fixed scores).",
}
out.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
print("frozen", out.name, "sha256", sha(out), "iterations", cfg["iterations"])
