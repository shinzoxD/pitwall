import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402

d = Path(__file__).parent / "dev_v5"
c = pd.read_parquet(d / "tel_it1400.parquet").rename(columns={"prediction": "cb6"})
for n, f in [("h6", "hgb_v6_leaf64"), ("m6", "mlp_v6"), ("cb8", "fresh_it1400"), ("h8", "hgb_v6_leaf64_fresh"),
             ("m8", "mlp_v6_fresh")]:
    c = c.merge(pd.read_parquet(d / f"{f}.parquet")[["row_id", "prediction"]].rename(columns={"prediction": n}), on="row_id")
is26 = c.session_key > 11000
combos = {"v6e3": ("cb6", "h6", "m6"), "v8e3": ("cb8", "h8", "m8"), "v8e3_h6": ("cb8", "h6", "m8"),
          "v8e3_cb8_only": ("cb8", "h6", "m6")}
for name, (a, b, m) in combos.items():
    c[name] = .375 * c[a] + .375 * c[b] + .25 * c[m]
    e = (c.target_lap_time - c[name]).abs()
    print(f"{name}: all {e.mean():.5f} orig {e[~is26].mean():.5f} 2026 {e[is26].mean():.5f} median {e.median():.4f}")
print("v8e3 - v6e3:", L.race_bootstrap(c, "v8e3", "v6e3"))
print("v8e3 - v6e3 (2026):", L.race_bootstrap(c.loc[is26], "v8e3", "v6e3"))
c[["row_id", "session_key", "target_lap_time"]].assign(prediction=c.v8e3).to_parquet(d / "v8e3_blend.parquet", index=False)
