import sys
from pathlib import Path

import pandas as pd

DEV = Path(__file__).parent / "dev"
a, b = sys.argv[1], sys.argv[2]
ref = pd.read_parquet(DEV / "references.parquet")[["row_id", "session_key", "target_lap_time"]]
pa = pd.read_parquet(DEV / f"{a}.parquet")[["row_id", "prediction"]].rename(columns={"prediction": "a"})
pb = pd.read_parquet(DEV / f"{b}.parquet")[["row_id", "prediction"]].rename(columns={"prediction": "b"})
df = ref.merge(pa, on="row_id").merge(pb, on="row_id")
trend = df.session_key.isin([9939, 9947])
for w in (0, .25, .5, .75, 1):
    p = (1 - w) * df.a + w * df.b
    e = (df.target_lap_time - p).abs()
    print(f"w_{b}={w:.2f} all {e.mean():.4f} dry {e[~trend].mean():.4f} trend {e[trend].mean():.4f} rmse {((df.target_lap_time - p) ** 2).mean() ** .5:.4f}")
