"""UNOFFICIAL early look at Qatar 2026 on the FULL race (VSC shim), from the preview download.
Never counted: official scores come from score_new_races.ps1 after the 48 h rule. Writes v4/vscfix_preview/.
Task-A recipes without car telemetry only (no car data downloaded for Qatar yet).

    python v4/preview_vscfix.py v4/frozen_recipe_v9e3.json [more recipes]
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import parser_shim  # noqa: E402
import vscfix_data as F  # noqa: E402
import v6  # noqa: E402
sys.path.insert(0, str(L.ROOT / "src"))
from pitwall_bench import data  # noqa: E402

QRAW = HERE / "preview" / "11428" / "raw"
sess = json.loads((QRAW / "session.json").read_text(encoding="utf-8"))
sess = sess[0] if isinstance(sess, list) else sess
qd = QRAW / "2026" / "11428"
q = data.normalize_session(sess, parser_shim.fix_raw({ep: json.loads((qd / f"{ep}.json").read_text(encoding="utf-8"))
                                                      for ep in data.ENDPOINTS}))
late = pd.concat([pd.read_parquet(F.late_fixed()), q[pd.read_parquet(F.LATE_FIXED).columns]], ignore_index=True)
dst = HERE / "vscfix_preview" / "late_plus_qatar_fixed.parquet"
dst.parent.mkdir(parents=True, exist_ok=True)
late.to_parquet(dst, index=False)
print("Qatar clean targets (fixed):", int(q.is_clean_target.fillna(False).sum()))
v6.RAW_DIRS.append(QRAW)
F.patch_modules()
L.EXTERNAL = F.EXTERNAL_FIXED
import score_late2026 as S  # noqa: E402
S.LATE = dst
S.HERE = HERE / "vscfix_preview"
for r in sys.argv[1:]:
    print("==", r)
    S.main(r)
