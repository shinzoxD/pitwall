import pandas as pd

for f in ["artifacts/datasets/quality-v3/laps.parquet", "artifacts/datasets/season-2026-external-v3/laps.parquet"]:
    d = pd.read_parquet(f)
    print(f, d.shape)
    print(list(d.columns))
    g = d.groupby("session_key").agg(date=("date_start", "min"), circ=("circuit_short_name", "first"),
                                     laps=("lap_number", "max"), drivers=("driver_number", "nunique"))
    print(g.sort_values("date").to_string())

p = pd.read_parquet("artifacts/final/quality-v3/external2026/predictions.parquet")
print(p.shape, list(p.columns))
print(p.head(3).T)
