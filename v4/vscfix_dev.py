"""VSC-wording fix (parser_shim.py) on the Task B dev walk-forward.

Same 48 dev races, Task B timing, V10C-B shape (V9E3 config + car telemetry, CatBoost, seed 17). The 2026
dataset is season-2026-external-v3fix (same raw files, shim applied) and the race-control features read
shim-fixed messages. 2023-2025 data contain no short VSC wording, so 2024-25 dev predictions cannot change
(their training sets only hold earlier races); only the 19 2026 races are affected.

Reported: (1) on the SAME rows as the original Task B run (dev_v5/taskb_cb_v10.parquet), paired whole-race
interval; (2) on all targets of the fixed data (more 2026 laps: after a VSC), with Task B references.
Rule fixed before running: the fix is a bug fix and is kept unless it is clearly worse on the same rows
(interval of fixed - original entirely > 0).

    python v4/vscfix_dev.py [extra]     extra = also add the FastF1 2018-2022 history (V11 setup)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import v5  # noqa: E402
import v6  # noqa: E402
import v9  # noqa: E402
import v10  # noqa: E402
import taskb  # noqa: E402
import parser_shim  # noqa: E402

EXTRA = len(sys.argv) > 1 and sys.argv[1] == "extra"
# optional config overrides, e.g. iterations=2800 (tag gets a suffix; compared also with vscfix_extra)
OVR = {k: (int(v) if v.isdigit() else float(v)) for k, v in (a.split("=") for a in sys.argv[2:] if "=" in a)}
FIX = L.ROOT / "artifacts/datasets/season-2026-external-v3fix/laps.parquet"
_orig_rc = v9.race_control
v9.race_control = lambda keys: {k: parser_shim.fix_messages(v) for k, v in _orig_rc(keys).items()}

o = taskb.build(L.ORIGINAL, "original")
x = taskb.build(FIX, "external2026fix")
races = L.race_order(o)[-29:] + L.race_order(x)
base = v5.add_era_counter(pd.concat([o, x], ignore_index=True))
parts = [base]
if EXTRA:
    FF = L.ROOT / "artifacts/datasets/fastf1-v11"
    v6.RAW_DIRS.append(FF / "raw")
    f = taskb.build(FF / "laps.parquet", "fastf1v11")
    counter, seen = {}, {}
    era = f.groupby("session_key").season.first()
    for r in L.race_order(f):
        e = 2017 if era[r] <= 2021 else 2022
        counter[r] = seen.get(e, 0)
        seen[e] = counter[r] + 1
    f["races_into_era"] = f.session_key.map(counter).astype(float)
    parts.append(f)
SPRINTS = "sprints" in sys.argv  # V12 check (2026-12-09): 2023-2026 sprint races as extra TRAINING rows only
if SPRINTS:
    SP = L.ROOT / "artifacts/datasets/sprints-v12"
    v6.RAW_DIRS.append(SP / "raw")
    s = taskb.build(SP / "laps.parquet", "sprints12")
    # races_into_era = number of base races of the same era that started before the sprint (that weekend's
    # GP counter); existing races' counters unchanged
    rd = base.groupby("session_key").agg(d=("session_date", "min"), season=("season", "first"))
    sd = s.groupby("session_key").agg(d=("session_date", "min"), season=("season", "first"))
    rd_era = np.where(rd.season >= 2026, 2026, 2022)
    cnt = {k: int(((rd_era == (2026 if r.season >= 2026 else 2022)) & (rd.d < r.d)).sum()) for k, r in sd.iterrows()}
    s["races_into_era"] = s.session_key.map(cnt).astype(float)
    parts.append(s)  # not added to `races`: sprints are never targets
cfg = json.loads((HERE / "frozen_recipe_v9e3.json").read_text(encoding="utf-8"))["config"]
NOTEL = "notel" in sys.argv  # live-capable variant: no car-telemetry features (live feed has none yet)
cfg = {**cfg, "extra_numeric": cfg["extra_numeric"] + ([] if NOTEL else v10.TEL10_FEATURES), **OVR}
feat = pd.concat(parts, ignore_index=True)
elig = feat.loc[feat.target_eligible].copy()
targets = [(r, elig.loc[elig.session_key.eq(r)]) for r in races if elig.session_key.eq(r).any()]
print("targets", sum(len(t) for _, t in targets), "2026 targets", int(elig.session_key.isin(L.race_order(x)).sum()), flush=True)
tag = (("vscfix_extra" if EXTRA else "vscfix") + ("_notel" if NOTEL else "") + ("_sprints" if SPRINTS else "")
       + "".join(f"_{k}{v}" for k, v in OVR.items()))
t0 = time.perf_counter()
out = L.walk_forward(elig, targets, cfg, seeds=(17,))
refs = pd.concat([te.assign(**{n: fn(te) for n, fn in L.REFERENCES.items()})[["row_id", *L.REFERENCES]] for _, te in targets])
out = out.merge(refs, on="row_id", how="left")
out.to_parquet(HERE / "dev_v5" / f"{tag}_cb_v10.parquet", index=False)
print(tag, "all-target MAE", round(float(np.abs(out.target_lap_time - out.prediction).mean()), 5), f"{time.perf_counter() - t0:.0f}s")

old = pd.read_parquet(HERE / "dev_v5" / "taskb_cb_v10.parquet")[["row_id", "prediction"]].rename(columns={"prediction": "orig"})
df = out.merge(old, on="row_id")
y = df.target_lap_time
s26 = df.session_key.isin(L.race_order(x))
res = {"tag": tag, "same_rows": len(df), "new_mae": float(np.abs(y - df.prediction).mean()), "orig_mae": float(np.abs(y - df.orig).mean())}
res["ci"] = L.race_bootstrap(df.assign(new=df.prediction), "new", "orig")
d26 = df.loc[s26]
res["mae_2026_new"] = float(np.abs(d26.target_lap_time - d26.prediction).mean())
res["mae_2026_orig"] = float(np.abs(d26.target_lap_time - d26.orig).mean())
res["ci_2026"] = L.race_bootstrap(d26.assign(new=d26.prediction), "new", "orig")
per = d26.assign(a=np.abs(d26.target_lap_time - d26.prediction), b=np.abs(d26.target_lap_time - d26.orig)).groupby("session_key")[["a", "b"]].mean()
res["races_better_2026"] = f"{int((per.a < per.b).sum())}/{len(per)}"
a26 = out.loc[out.session_key.isin(L.race_order(x))]
res["all_2026_targets"] = len(a26)
res["all_2026_mae"] = float(np.abs(a26.target_lap_time - a26.prediction).mean())
res["all_2026_last_clean"] = float(np.abs(a26.target_lap_time - a26.last_clean).mean())
res["kept"] = not (res["ci"][0] > 0)
if OVR:  # tuning check: compare with the same setup without the override, on all targets
    # same setup without the override (fixed 2026-12-05: the notel reference used to omit "_notel")
    ref = pd.read_parquet(HERE / "dev_v5" / f"{'vscfix_extra' if EXTRA else 'vscfix'}{'_notel' if NOTEL else ''}_cb_v10.parquet")[["row_id", "prediction"]]
    dd = out.merge(ref.rename(columns={"prediction": "ref"}), on="row_id").assign(new=lambda d: d.prediction)
    res["vs_no_override"] = {"rows": len(dd), "new": float(np.abs(dd.target_lap_time - dd.new).mean()),
                             "ref": float(np.abs(dd.target_lap_time - dd.ref).mean()), "ci": L.race_bootstrap(dd, "new", "ref")}
    res["adopt_override"] = res["vs_no_override"]["ci"][1] < 0
print(json.dumps(res, indent=1))
(HERE / "dev_v5" / f"{tag}_decide.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
