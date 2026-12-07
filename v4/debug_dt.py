import pandas as pd

f = pd.read_parquet("v4/cache/original_v4_features.parquet")
print(f.prediction_time.dtype, f.label_available_at.dtype)
print(pd.to_datetime(f.prediction_time.iloc[:2], utc=True).astype("int64").tolist())
print(pd.to_datetime(f.label_available_at.iloc[:2], utc=True).astype("int64").tolist())
print(f[["field_n_w1", "field_n_w3"]].describe().round(1).to_string())
