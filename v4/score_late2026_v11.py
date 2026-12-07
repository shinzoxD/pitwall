"""Score a frozen V11-type recipe on late-2026 races: Task B timing + extra 2018-2022 history (FastF1) +
VSC-wording shim. Same once-only rules as the other scorers; writes v4/late2026_v11/<recipe>/<race>.json.

The recipe pins the data: sha256 of the extra-history file, the fixed 2026 file and parser_shim.py. If any
differs, nothing is scored. Races in exclude_late_races are skipped (seen before the recipe was frozen).

    python v4/score_late2026_v11.py v4/frozen_recipe_v11b.json [--dryrun]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import v5  # noqa: E402
import v6  # noqa: E402
import taskb  # noqa: E402
import vscfix_data as F  # noqa: E402

FF = L.ROOT / "artifacts/datasets/fastf1-v11"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def extra_history(tol: float, tel: bool) -> pd.DataFrame:
    v6.RAW_DIRS.append(FF / "raw")
    f = taskb.build(FF / "laps.parquet", "fastf1v11", tol, tel)
    counter, seen = {}, {}
    era = f.groupby("session_key").season.first()
    for r in L.race_order(f):  # own regulation-era counter (2017-2021 cars, 2022 cars)
        e = 2017 if era[r] <= 2021 else 2022
        counter[r] = seen.get(e, 0)
        seen[e] = counter[r] + 1
    f["races_into_era"] = f.session_key.map(counter).astype(float)
    return f


def main(recipe_path: str, dry: bool = False):
    import v10
    recipe_file = Path(recipe_path)
    recipe = json.loads(recipe_file.read_text(encoding="utf-8"))
    pins = recipe["data"]
    for name, path in [("extra_history_sha256", FF / "laps.parquet"), ("external_fixed_sha256", F.EXTERNAL_FIXED),
                       ("parser_shim_sha256", HERE / "parser_shim.py")]:
        if sha(path) != pins[name]:
            raise SystemExit(f"{path} differs from the frozen recipe ({name}); not scored")
    tol = float(recipe["timing"]["tol_seconds"])
    tel = bool(set(recipe["config"].get("extra_numeric", [])) & set(v10.TEL10_FEATURES))
    F.patch_modules()
    out_dir = HERE / ("late2026_v11_dryrun" if dry else "late2026_v11") / recipe_file.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    o = taskb.build(L.ORIGINAL, "original", tol, tel)
    x = taskb.build(F.EXTERNAL_FIXED, "external2026", tol, tel)  # cache name mapped to external2026fix
    if dry:
        last = L.race_order(x)[-1]
        n, x = x.loc[x.session_key.eq(last)].copy(), x.loc[~x.session_key.eq(last)].copy()
        recipe = {**recipe, "seeds": recipe["seeds"][:1], "config": {**recipe["config"], "iterations": 100, "device": "CPU"}}
    else:
        if not F.LATE.exists():
            raise SystemExit("No late-2026 data yet")
        late = F.late_fixed()
        if tel:
            lr = pd.read_parquet(late, columns=["session_key", "driver_number"]).drop_duplicates()
            missing = [f"{s}/{d}" for s, d in zip(lr.session_key, lr.driver_number)
                       if not (v10.CAR_DIR / str(int(s)) / f"{int(d)}.parquet").exists()]
            if missing:
                raise SystemExit(f"car_data missing for {len(missing)} late driver-races; run fetch_car_data.py --late. Not scored.")
        n = taskb.build(late, f"late2026fix_{sha(late)[:12]}", tol, tel)
    base = v5.add_era_counter(pd.concat([o, x, n], ignore_index=True))
    feat = pd.concat([base, extra_history(tol, tel)], ignore_index=True)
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
               "task": f"B: forecast at lap start + {tol:g} s; VSC shim; + 2018-2022 history",
               "recipe_sha256": sha(recipe_file),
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
