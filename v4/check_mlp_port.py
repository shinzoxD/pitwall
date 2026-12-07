"""Check the library MLPModel matches the dev-script MLP quality on the last 6 dev races."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v6  # noqa: E402

HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE / "frozen_recipe_v6.json").read_text(encoding="utf-8"))["config"]
o, x = v6.build_v6(L.ORIGINAL, "original"), v6.build_v6(L.EXTERNAL, "external2026")
elig = pd.concat([o, x], ignore_index=True).loc[lambda f: f.target_eligible]
dev = pd.read_parquet(HERE / "dev_v5" / "mlp_v6.parquet")
rows = []
for r in L.race_order(x)[-6:]:
    te = elig.loc[elig.session_key.eq(r)]
    if te.empty:
        continue
    tr = elig.loc[elig.session_date < te.session_date.min()]
    p = L.MLPModel(cfg).fit(tr, 17).predict(te)
    d = dev.set_index("row_id").loc[te.row_id]
    rows.append({"race": r, "lib": float((te.target_lap_time.to_numpy() - p).__abs__().mean()),
                 "dev_script": float((d.target_lap_time - d.prediction).abs().mean())})
print(pd.DataFrame(rows).round(4).to_string(index=False))
