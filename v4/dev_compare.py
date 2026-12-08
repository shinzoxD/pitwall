"""Paired whole-race comparison of two dev walk-forward prediction files on their common rows.

    python v4/dev_compare.py dev_v5/<new>.parquet dev_v5/<base>.parquet dev_v5/<out>.json

Rule used by the pre-registered checks: adopt = upper end of the 95% whole-race bootstrap interval of
(new MAE - base MAE) < 0. Base file is named explicitly (the 2026-12-05 bug was an implicit wrong base).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402

new_f, base_f, out_f = (HERE / a for a in sys.argv[1:4])
new = pd.read_parquet(new_f)
base = pd.read_parquet(base_f)[["row_id", "prediction"]].rename(columns={"prediction": "base"})
df = new.merge(base, on="row_id").rename(columns={"prediction": "new"})
y = df.target_lap_time
per = df.assign(a=np.abs(y - df.new), b=np.abs(y - df.base)).groupby("session_key")[["a", "b"]].mean()
import vscfix_data as F  # noqa: E402
k26 = set(pd.read_parquet(F.EXTERNAL_FIXED, columns=["session_key"]).session_key.astype(int))
s26 = df.session_key.astype(int).isin(k26)
res = {"new": new_f.name, "base": base_f.name, "rows": len(df), "races": len(per),
       "new_mae": float(np.abs(y - df.new).mean()), "base_mae": float(np.abs(y - df.base).mean()),
       "ci": L.race_bootstrap(df, "new", "base"), "races_better": f"{int((per.a < per.b).sum())}/{len(per)}",
       "mae_2026_new": float(np.abs(y[s26] - df.new[s26]).mean()),
       "mae_2026_base": float(np.abs(y[s26] - df.base[s26]).mean())}
res["adopt"] = bool(res["ci"][1] < 0)
print(json.dumps(res, indent=1))
out_f.write_text(json.dumps(res, indent=2), encoding="utf-8")
