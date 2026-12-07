"""Development configs that need the V4b car-ahead features (same dev protocol as dev_run.py)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev_run as D  # noqa: E402
import v4b  # noqa: E402
import v4lib as L  # noqa: E402

A = v4b.AHEAD_FEATURES
D.CONFIGS.update({
    "v4b": {"v4_features": True, "driver_id": False, "iterations": 450, "extra_numeric": A},
    "v4b_it900": {"v4_features": True, "driver_id": False, "iterations": 900, "extra_numeric": A},
    "v4b_it1400_lr025": {"v4_features": True, "driver_id": False, "iterations": 1400,
                         "learning_rate": .025, "extra_numeric": A},
    # anchor variants (drying-track / fast-trend robustness)
    "v4b_base_last": {"v4_features": True, "driver_id": False, "iterations": 450, "extra_numeric": A,
                      "base": "last"},
    "v4b_base_field1": {"v4_features": True, "driver_id": False, "iterations": 450, "extra_numeric": A,
                        "base": "median5+field:1.0"},
    "v4b_base_field05": {"v4_features": True, "driver_id": False, "iterations": 450, "extra_numeric": A,
                         "base": "median5+field:0.5"},
    "v4b_base_last_it1400": {"v4_features": True, "driver_id": False, "iterations": 1400, "learning_rate": .025,
                             "extra_numeric": A, "base": "last"},
})


def load_dev():
    feat = v4b.build_v4b(L.ORIGINAL, "original")
    elig = feat.loc[feat.target_eligible].copy()
    dev_races = L.race_order(feat)[-D.N_DEV:]
    return elig, [(r, elig.loc[elig.session_key.eq(r)]) for r in dev_races]


D.load_dev = load_dev

if __name__ == "__main__":
    if sys.argv[1] == "--build":
        f = v4b.build_v4b(L.ORIGINAL, "original")
        e = f.loc[f.target_eligible]
        print(e[A].describe().T.round(3).to_string())
        print("coverage:", e[A].notna().mean().round(3).to_dict())
        x = v4b.build_v4b(L.EXTERNAL, "external2026")
        print("ext built", len(x))
    else:
        seeds = (17,)
        args = sys.argv[1:]
        if args[0].startswith("--seeds="):
            seeds = tuple(int(s) for s in args[0].split("=")[1].split(","))
            args = args[1:]
        for n in args:
            D.run(n, seeds)
