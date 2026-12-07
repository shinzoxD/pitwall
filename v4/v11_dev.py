"""V11 dev: does more TRAINING history (2018-2022 races via FastF1, v11_dataset.py) help?

Same 48 dev races, same Task B timing, same model shape as the Task B CatBoost+telemetry run
(dev_v5/taskb_cb_v10.parquet, seed 17). The only change: the extra races are added to every training set
(all of them are earlier than every dev race). Dev-race features are identical to that run (the extra races
get their own regulation-era counter: 2017-2021 cars and 2022 cars counted separately), so any difference
comes from the added training rows. Car-telemetry features are missing (NaN) for the extra races.

Rule fixed before running: adopt only if the paired whole-race 95% interval of (V11 - Task B cb) is < 0
and the 2026 races are not worse.

    python v4/v11_dev.py            -> dev_v5/v11_cb_v10.parquet + verdict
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
import v10  # noqa: E402
import taskb  # noqa: E402

FF = L.ROOT / "artifacts/datasets/fastf1-v11"
v6.RAW_DIRS.append(FF / "raw")  # sector times / speed traps and race-control messages of the extra races

o, x = taskb.build(L.ORIGINAL, "original"), taskb.build(L.EXTERNAL, "external2026")
f = taskb.build(FF / "laps.parquet", "fastf1v11")
races = L.race_order(o)[-29:] + L.race_order(x)

base = v5.add_era_counter(pd.concat([o, x], ignore_index=True))
counter, seen = {}, {}
era = f.groupby("session_key").season.first()
for r in L.race_order(f):
    e = 2017 if era[r] <= 2021 else 2022
    counter[r] = seen.get(e, 0)
    seen[e] = counter[r] + 1
f["races_into_era"] = f.session_key.map(counter).astype(float)

cfg = json.loads((HERE / "frozen_recipe_v9e3.json").read_text(encoding="utf-8"))["config"]
cfg = {**cfg, "extra_numeric": cfg["extra_numeric"] + v10.TEL10_FEATURES}
feat = pd.concat([base, f], ignore_index=True)
elig = feat.loc[feat.target_eligible].copy()
print("extra races", f.session_key.nunique(), "extra eligible rows", int(f.target_eligible.sum()),
      "dev-era rows", int(base.target_eligible.sum()), flush=True)
targets = [(r, elig.loc[elig.session_key.eq(r)]) for r in races if elig.session_key.eq(r).any()]
t0 = time.perf_counter()
out = L.walk_forward(elig, targets, cfg, seeds=(17,))
out.to_parquet(HERE / "dev_v5" / "v11_cb_v10.parquet", index=False)
print("V11 48 MAE", round(L.metrics(out.target_lap_time, out.prediction)["mae"], 5), f"{time.perf_counter() - t0:.0f}s")

ref = pd.read_parquet(HERE / "dev_v5" / "taskb_cb_v10.parquet")[["row_id", "prediction"]].rename(columns={"prediction": "cbB"})
df = out.merge(ref, on="row_id")
df["v11"] = df.prediction
y = df.target_lap_time
print("rows", len(df), "V11", round(np.abs(y - df.v11).mean(), 5), "cbB", round(np.abs(y - df.cbB).mean(), 5))
ci = L.race_bootstrap(df, "v11", "cbB")
per = df.assign(a=np.abs(y - df.v11), b=np.abs(y - df.cbB)).groupby("session_key")[["a", "b"]].mean()
s26 = df.session_key.isin(L.race_order(x))
d26 = np.abs(y - df.v11)[s26].mean() - np.abs(y - df.cbB)[s26].mean()
dold = np.abs(y - df.v11)[~s26].mean() - np.abs(y - df.cbB)[~s26].mean()
print(f"V11 - cbB {np.abs(y - df.v11).mean() - np.abs(y - df.cbB).mean():+.4f}, 95% CI {ci}, "
      f"better in {(per.a < per.b).sum()}/{len(per)} races; 2024-25 {dold:+.4f}; 2026 {d26:+.4f}")
ok = ci[1] < 0 and d26 <= 0
print("VERDICT:", "PASS (candidate for freezing)" if ok else "FAIL (not adopted)")
(HERE / "dev_v5" / "v11_decide.json").write_text(json.dumps(
    {"v11_mae": float(np.abs(y - df.v11).mean()), "cbB_mae": float(np.abs(y - df.cbB).mean()), "ci": ci,
     "races_better": int((per.a < per.b).sum()), "d_2024_25": float(dold), "d_2026": float(d26), "pass": bool(ok)},
    indent=2), encoding="utf-8")
