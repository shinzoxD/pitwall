import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v4b  # noqa: E402

p = pd.read_parquet(Path(__file__).parent / "dev_v5" / "v8e3_blend.parquet")
feat = pd.concat([v4b.build_v4b(L.ORIGINAL, "original"), v4b.build_v4b(L.EXTERNAL, "external2026")], ignore_index=True)
d = p.merge(feat[["row_id", "prior_clean_last", "circuit_short_name", "year"]], on="row_id")
g = d.assign(m=(d.target_lap_time - d.prediction).abs(), l=(d.target_lap_time - d.prior_clean_last).abs()) \
     .groupby("session_key").agg(circ=("circuit_short_name", "first"), year=("year", "first"), model=("m", "mean"),
                                 last=("l", "mean"), n=("m", "size"))
print("races where V8E3 beats last clean lap:", int((g.model < g["last"]).sum()), "of", len(g))
print("2026:", int(((g.model < g["last"]) & g.year.eq(2026)).sum()), "of", int(g.year.eq(2026).sum()))
print("worst ratio races:\n", g.assign(ratio=g.model / g["last"]).sort_values("ratio", ascending=False).head(4).round(3).to_string())
print("V8E3 vs last bootstrap:", L.race_bootstrap(d.rename(columns={"prior_clean_last": "last"}), "prediction", "last"))
