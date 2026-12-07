import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "v4"
feat = L.build_v4(L.ORIGINAL, "original")
pred = pd.read_parquet(Path(__file__).parent / "dev" / f"{name}.parquet")
ref = pd.read_parquet(Path(__file__).parent / "dev" / "references.parquet")
df = pred.merge(ref[["row_id", "last_clean", "v3_native_frozen"]], on="row_id")
df = df.merge(feat[["row_id", "circuit_short_name", "year", "track_temperature", "wind_speed"]], on="row_id")
df["r"] = df.target_lap_time - df.prediction
g = df.groupby("session_key").agg(circ=("circuit_short_name", "first"), year=("year", "first"), n=("r", "size"),
    bias=("r", "median"), v4=("r", lambda x: x.abs().mean()),
    last=("last_clean", lambda x: (df.loc[x.index, "target_lap_time"] - x).abs().mean()),
    v3=("v3_native_frozen", lambda x: (df.loc[x.index, "target_lap_time"] - x).abs().mean()),
    wind=("wind_speed", "mean"))
g["v4_vs_last"] = g.v4 - g["last"]
print(g.round(3).to_string())
print("races where v4 beats last_clean:", int((g.v4_vs_last < 0).sum()), "of", len(g))
