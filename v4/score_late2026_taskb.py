"""Score a frozen TASK-B recipe (forecast at lap start + TOL s, see taskb.py) on late-2026 races.

Same rules as score_late2026.py: each race predicted by a model trained on all races that started
before it, scored once, never overwritten (v4/late2026_taskb/<recipe>/<race>.json). Races listed in
the recipe's exclude_late_races are skipped. References (repeat last clean lap etc.) are computed under
the same Task-B timing. Task-A scores are not touched.

    python v4/score_late2026_taskb.py v4/frozen_recipe_v10c_b.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v5  # noqa: E402
import taskb  # noqa: E402

HERE = Path(__file__).resolve().parent
LATE = L.ROOT / "artifacts/datasets/season-2026-late-v3/laps.parquet"


def main(recipe_path: str, dry: bool = False):
    import v10
    recipe_file = Path(recipe_path)
    recipe = json.loads(recipe_file.read_text(encoding="utf-8"))
    tol = float(recipe["timing"]["tol_seconds"])
    tel = bool(set(recipe["config"].get("extra_numeric", [])) & set(v10.TEL10_FEATURES))
    out_dir = HERE / ("late2026_taskb_dryrun" if dry else "late2026_taskb") / recipe_file.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    o = taskb.build(L.ORIGINAL, "original", tol, tel)
    x = taskb.build(L.EXTERNAL, "external2026", tol, tel)
    if dry:
        last = L.race_order(x)[-1]
        n, x = x.loc[x.session_key.eq(last)].copy(), x.loc[~x.session_key.eq(last)].copy()
        recipe = {**recipe, "seeds": recipe["seeds"][:1], "config": {**recipe["config"], "iterations": 100, "device": "CPU"}}
    else:
        if not LATE.exists():
            raise SystemExit("No late-2026 data yet")
        late_sha = hashlib.sha256(LATE.read_bytes()).hexdigest()[:12]
        if tel:
            lr = pd.read_parquet(LATE, columns=["session_key", "driver_number"]).drop_duplicates()
            missing = [f"{s}/{d}" for s, d in zip(lr.session_key, lr.driver_number)
                       if not (v10.CAR_DIR / str(int(s)) / f"{int(d)}.parquet").exists()]
            if missing:
                raise SystemExit(f"car_data missing for {len(missing)} late driver-races; run fetch_car_data.py --late. Not scored.")
        n = taskb.build(LATE, f"late2026_{late_sha}", tol, tel)
    feat = v5.add_era_counter(pd.concat([o, x, n], ignore_index=True))
    elig = feat.loc[feat.target_eligible]
    not_tests = {int(k) for k in recipe.get("exclude_late_races", [])}
    for race in L.race_order(n):
        if int(race) in not_tests:
            print(race, "seen before this recipe was frozen; not a test for it, skipped")
            continue
        target_file = out_dir / f"{race}.json"
        if target_file.exists():
            print(race, "already scored; kept unchanged")
            continue
        frame = elig.loc[elig.session_key.eq(race)]
        if frame.empty:
            continue
        pred = L.walk_forward(elig, [(race, frame)], recipe["config"], seeds=tuple(recipe["seeds"]))
        df = frame[["row_id", "session_key", "target_lap_time"]].merge(pred[["row_id", "prediction"]], on="row_id")
        for name, fn in L.REFERENCES.items():
            df[name] = fn(frame)
        res = {"race": int(race), "circuit": str(frame.circuit_short_name.iloc[0]), "targets": len(df),
               "task": f"B: forecast at lap start + {tol:g} s", "recipe_sha256": hashlib.sha256(recipe_file.read_bytes()).hexdigest(),
               "trained_on_races": int(elig.loc[elig.session_date < frame.session_date.min(), "session_key"].nunique()),
               "metrics": {m: L.metrics(df.target_lap_time, df[m if m != "model" else "prediction"])
                           for m in ["model", *L.REFERENCES]},
               "scored_utc": pd.Timestamp.now("UTC").isoformat()}
        df.to_parquet(out_dir / f"{race}_predictions.parquet", index=False)
        target_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({k: res[k] for k in ["race", "circuit", "targets"]}),
              {m: round(v["mae"], 4) for m, v in res["metrics"].items()})


if __name__ == "__main__":
    main(sys.argv[1], dry="--dryrun" in sys.argv)
