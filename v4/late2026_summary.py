"""Head-to-head table of every frozen recipe on the late-2026 races scored so far."""
import json
import sys
from pathlib import Path

import pandas as pd

root = Path(__file__).parent / (sys.argv[1] if len(sys.argv) > 1 else "late2026")
rows = []
for f in sorted(root.glob("*/*.json")):
    r = json.loads(f.read_text(encoding="utf-8"))
    for m, v in r["metrics"].items():
        rows.append({"recipe": f.parent.name, "race": r["circuit"], "metric": m, "mae": v["mae"], "n": v["n"]})
if not rows:
    print("No late-2026 races scored yet.")
else:
    df = pd.DataFrame(rows)
    model = df.loc[df.metric.eq("model")].pivot(index="recipe", columns="race", values="mae")
    model["pooled"] = df.loc[df.metric.eq("model")].groupby("recipe").apply(
        lambda g: (g.mae * g.n).sum() / g.n.sum(), include_groups=False)
    # V10C / Task-B recipes skip Las Vegas (seen before they were frozen): also pool on the races every recipe has
    races = [c for c in model.columns if c != "pooled"]
    common = [r for r in races if model[r].notna().all()]
    if common and len(common) < len(races):
        sub = df.loc[df.metric.eq("model") & df.race.isin(common)]
        model["pooled_common"] = sub.groupby("recipe").apply(lambda g: (g.mae * g.n).sum() / g.n.sum(),
                                                             include_groups=False)
    ref = df.loc[df.metric.ne("model")].drop_duplicates(["race", "metric"]).pivot(index="metric", columns="race", values="mae")
    print("Model MAE by recipe (s):\n" + model.round(4).sort_values("pooled").to_string())
    print("\nReferences (s):\n" + ref.round(4).to_string())
