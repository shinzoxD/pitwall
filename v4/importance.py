"""Feature importance (CatBoost PredictionValuesChange) for the frozen V4 recipe, CPU fit on all 90 races."""
import json
import sys
from pathlib import Path

import pandas as pd
from catboost import CatBoostRegressor, Pool

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4b  # noqa: E402
import v4lib as L  # noqa: E402

HERE = Path(__file__).resolve().parent
recipe = json.loads((HERE / "frozen_recipe.json").read_text(encoding="utf-8"))
cfg = recipe["config"]
feat = pd.concat([v4b.build_v4b(L.ORIGINAL, "original"), v4b.build_v4b(L.EXTERNAL, "external2026")], ignore_index=True)
tr = feat.loc[feat.target_eligible]
num, cats = L.feature_lists(cfg)
cols = num + cats
m = CatBoostRegressor(iterations=700, depth=6, learning_rate=.05, loss_function="MAE", l2_leaf_reg=10,
                      random_seed=17, thread_count=6, verbose=False, allow_writing_files=False)
y = tr.target_lap_time.to_numpy(float) - L.base_values(tr, cfg)
m.fit(tr[cols], y, cat_features=cats)
imp = pd.Series(m.get_feature_importance(Pool(tr[cols], y, cat_features=cats)), index=cols).sort_values(ascending=False)
imp.round(2).to_csv(HERE / "feature_importance_v4.csv", header=["importance"])
print(imp.round(2).head(20).to_string())
