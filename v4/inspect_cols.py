import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402

for p in (L.ORIGINAL, L.EXTERNAL):
    raw = pd.read_parquet(p)
    print(p.parent.name, raw.shape)
    print(list(raw.columns))
    for c in ("team_name", "team", "is_neutralized", "track_status"):
        if c in raw:
            print(c, raw[c].astype(str).value_counts().head(12).to_dict())
