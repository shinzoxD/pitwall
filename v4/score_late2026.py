"""Score a frozen recipe on late-2026 races (Las Vegas / Qatar / Abu Dhabi) as they arrive.

Each new race is predicted by a model trained on all races that started before it
(70 original + 20 reserved-2026 + earlier late-2026 races). Scores are written once per race
and never overwritten, so each race is a genuinely untouched test of the recipe frozen
before it was run.

    python v4/acquire_late2026.py
    python v4/score_late2026.py v4/frozen_recipe.json      (or the V5 recipe)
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

HERE = Path(__file__).resolve().parent
LATE = L.ROOT / "artifacts/datasets/season-2026-late-v3/laps.parquet"


def main(recipe_path: str, dry: bool = False):
    recipe_file = Path(recipe_path)
    recipe = json.loads(recipe_file.read_text(encoding="utf-8"))
    tag = recipe_file.stem
    out_dir = HERE / ("late2026_dryrun" if dry else "late2026") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    import v9  # superset of all V4-V9 feature columns
    import v10
    uses_car = bool(set(recipe["config"].get("extra_numeric", [])) & set(v10.TEL10_FEATURES))
    build = v10.build_v10 if uses_car else v9.build_v9  # older recipes: unchanged V9 path
    o = build(L.ORIGINAL, "original")
    x = build(L.EXTERNAL, "external2026")
    if dry:  # pretend the last reserved-2026 race is new: remove it from history, score it like a late race
        last = L.race_order(x)[-1]
        n, x = x.loc[x.session_key.eq(last)].copy(), x.loc[~x.session_key.eq(last)].copy()
        recipe = {**recipe, "seeds": recipe["seeds"][:1], "config": {**recipe["config"], "iterations": 100, "device": "CPU"}}
    else:
        if not LATE.exists():
            raise SystemExit("No late-2026 data yet; run acquire_late2026.py after the race archive is published")
        late_sha = hashlib.sha256(LATE.read_bytes()).hexdigest()[:12]
        if uses_car:  # car telemetry must be complete for every late race, else wait (no NaN-frozen cache)
            lr = pd.read_parquet(LATE, columns=["session_key", "driver_number"]).drop_duplicates()
            missing = [f"{s}/{d}" for s, d in zip(lr.session_key, lr.driver_number)
                       if not (v10.CAR_DIR / str(int(s)) / f"{int(d)}.parquet").exists()]
            if missing:
                raise SystemExit(f"car_data missing for {len(missing)} late driver-races (e.g. {missing[:3]}); "
                                 "run fetch_car_data.py --late first. Not scored.")
        n = build(LATE, f"late2026_{late_sha}")
    feat = v5.add_era_counter(pd.concat([o, x, n], ignore_index=True))
    elig = feat.loc[feat.target_eligible]
    not_tests = {int(k) for k in recipe.get("exclude_late_races", [])}  # races seen before this recipe froze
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
               "recipe_sha256": hashlib.sha256(recipe_file.read_bytes()).hexdigest(),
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
