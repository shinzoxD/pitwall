"""Where does V5 still miss? Error by lap-start state, 2023-25 dev vs 2026 dev."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v6  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "trend_l2_3_it1400"
feat = pd.concat([v6.build_v6(L.ORIGINAL, "original"), v6.build_v6(L.EXTERNAL, "external2026")], ignore_index=True)
p = pd.read_parquet(Path(__file__).parent / "dev_v5" / f"{name}.parquet")
df = p.merge(feat, on=["row_id", "session_key", "target_lap_time"], how="left")
df["err"] = (df.target_lap_time - df.prediction).abs()
df["signed"] = df.target_lap_time - df.prediction
df["last_err"] = (df.target_lap_time - df.prior_clean_last).abs()
df["era"] = np.where(df.year >= 2026, "2026", "2024-25")


def table(col, bins=None, labels=None):
    key = pd.cut(df[col], bins, labels=labels) if bins is not None else df[col]
    g = df.groupby([key, "era"], observed=True).agg(n=("err", "size"), mae=("err", "mean"), bias=("signed", "median"),
                                                    last=("last_err", "mean"))
    g["share_of_total_err"] = df.groupby([key, "era"], observed=True).err.sum() / df.groupby("era").err.sum().reindex(
        g.index.get_level_values(1)).to_numpy()
    print(f"\n== {col}\n" + g.round(3).unstack("era").to_string())


table("laps_since_clean", [0, 1, 2, 3, 100], ["1", "2", "3", "4+"])
table("stint_lap", [-1, 2, 5, 10, 20, 80], ["0-2", "3-5", "6-10", "11-20", "21+"])
table("ahead_gap_s", [-1, 1, 2, 5, 1e6], ["<1s", "1-2s", "2-5s", ">5s"])
table("compound")
table("tyre_age_at_stint_start", [-1, 0.5, 3, 100], ["new", "1-3", "4+"])
table("lap_number", [0, 10, 20, 40, 60, 100], ["<=10", "11-20", "21-40", "41-60", "61+"])
table("field_n_w1", [-1, 5, 10, 15, 40], ["<=5", "6-10", "11-15", "16+"])
print("\n== worst 2026 races by MAE")
print(df.loc[df.era.eq("2026")].groupby("circuit_short_name").agg(n=("err", "size"), mae=("err", "mean"),
      last=("last_err", "mean"), bias=("signed", "median")).sort_values("mae", ascending=False).round(3).head(8).to_string())
