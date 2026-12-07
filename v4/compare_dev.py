"""Per-race dev MAE for several saved walk-forward prediction files."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402

DEV = Path(__file__).parent / "dev"
names = sys.argv[1:]
feat = L.build_v4(L.ORIGINAL, "original")
ref = pd.read_parquet(DEV / "references.parquet")
df = ref[["row_id", "session_key", "target_lap_time", "last_clean"]]
for n in names:
    df = df.merge(pd.read_parquet(DEV / f"{n}.parquet")[["row_id", "prediction"]].rename(columns={"prediction": n}),
                  on="row_id", validate="one_to_one")
circ = feat.groupby("session_key").agg(circ=("circuit_short_name", "first"), year=("year", "first"))
cols = ["last_clean", *names]
g = df.groupby("session_key").apply(lambda x: pd.Series({c: (x.target_lap_time - x[c]).abs().mean() for c in cols}
                                                        | {"n": len(x)}), include_groups=False)
g = circ.join(g, how="inner")
print(g.round(3).to_string())
print("mean of race MAEs:", g[cols].mean().round(4).to_dict())
print("lap-weighted MAE:", {c: round(float((df.target_lap_time - df[c]).abs().mean()), 4) for c in cols})
dry = g.index[~g.circ.isin(["Spa-Francorchamps", "Silverstone"]) | g.year.ne(2025)]
sub = df.loc[df.session_key.isin(dry)]
print("excluding Spa/Silverstone 2025:", {c: round(float((sub.target_lap_time - sub[c]).abs().mean()), 4) for c in cols})
