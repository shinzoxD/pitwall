"""One-shot final evaluation of the frozen V4 recipe on the reserved 2026 races.

Refuses to run twice. Each 2026 race is predicted by a model fitted on all 70 original
races plus only the 2026 races that started before it (walk-forward). A diagnostic
'static' arm fits once on the 70 original races only, isolating the in-season update.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "final"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


DRY = "--dryrun" in sys.argv
if DRY:  # same code path on the last 3 ORIGINAL races as a stand-in for 2026; never touches 2026 labels
    OUT = HERE / "final_dryrun"


def main():
    if not DRY and ((OUT / "receipt.json").exists() or (OUT / "started.json").exists()):
        raise SystemExit("Final 2026 evaluation already started/completed; refusing to rerun.")
    recipe_path = HERE / ("frozen_recipe_draft.json" if DRY else "frozen_recipe.json")
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    identity = {"recipe_sha256": sha(recipe_path), "v4lib_sha256": sha(HERE / "v4lib.py"),
                "v4b_sha256": sha(HERE / "v4b.py"), "intervals_sha256": sha(HERE / "intervals.py"),
                "final_script_sha256": sha(Path(__file__)), "protocol_sha256": sha(HERE / "PROTOCOL.md"),
                "original_sha256": sha(L.ORIGINAL), "external_sha256": sha(L.EXTERNAL)}
    (OUT / "started.json").write_text(json.dumps({"started_utc": pd.Timestamp.now("UTC").isoformat(),
                                                  **identity}, indent=2), encoding="utf-8")
    t = time.perf_counter()
    import v4b
    orig = v4b.build_v4b(L.ORIGINAL, "original")
    if DRY:
        pseudo = L.race_order(orig)[-3:]
        ext = orig.loc[orig.session_key.isin(pseudo)].copy()
        orig = orig.loc[~orig.session_key.isin(pseudo)].copy()
    else:
        ext = v4b.build_v4b(L.EXTERNAL, "external2026")
    orig_e, ext_e = orig.loc[orig.target_eligible], ext.loc[ext.target_eligible]
    history = pd.concat([orig_e, ext_e], ignore_index=True)
    targets = [(r, ext_e.loc[ext_e.session_key.eq(r)]) for r in L.race_order(ext)
               if ext_e.session_key.eq(r).any()]
    cfg, seeds = recipe["config"], tuple(recipe["seeds"])
    if DRY:
        cfg, seeds = {**cfg, "iterations": 50, "device": "CPU"}, seeds[:1]
    wf = L.walk_forward(history, targets, cfg, seeds=seeds, refit_every=1)
    static = L.walk_forward(orig_e, [(0, ext_e)], cfg, seeds=seeds)  # one fit on 2023-2025 only

    if DRY:
        saved = ext_e[["row_id"]].assign(native_prediction=ext_e.prior_clean_median_5.to_numpy(),
                                         ensemble_prediction=ext_e.prior_clean_median_5.to_numpy())
    else:
        saved = pd.read_parquet(L.ROOT / "artifacts/final/quality-v3/external2026/predictions.parquet")
    df = ext_e[["row_id", "session_key", "target_lap_time"]].copy()
    for name, fn in L.REFERENCES.items():
        df[name] = fn(ext_e)
    df = df.merge(wf[["row_id", "prediction"]].rename(columns={"prediction": "v4_walkforward"}), on="row_id",
                  validate="one_to_one")
    df = df.merge(static[["row_id", "prediction"]].rename(columns={"prediction": "v4_static"}), on="row_id",
                  validate="one_to_one")
    df = df.merge(saved[["row_id", "native_prediction", "ensemble_prediction"]].rename(columns={
        "native_prediction": "v3_native_frozen", "ensemble_prediction": "v3_blend_frozen"}),
        on="row_id", validate="one_to_one")
    assert DRY or len(df) == 9605, len(df)
    df.to_parquet(OUT / "predictions.parquet", index=False)

    models = ["v4_walkforward", "v4_static", "v3_native_frozen", "v3_blend_frozen", *L.REFERENCES]
    table = {m: L.metrics(df.target_lap_time, df[m]) for m in models}
    ref = recipe["strongest_dev_reference"]
    contrasts = {}
    for a in ["v4_walkforward", "v4_static"]:
        for b in [*L.REFERENCES, "v3_native_frozen", "v3_blend_frozen"]:
            contrasts[f"{a} - {b}"] = {"mae_diff": table[a]["mae"] - table[b]["mae"],
                                       "race_bootstrap_95": L.race_bootstrap(df, a, b)}
    per_race = df.groupby("session_key").apply(lambda g: pd.Series(
        {m: (g.target_lap_time - g[m]).abs().mean() for m in ["v4_walkforward", "v3_native_frozen", ref]}
        | {"n": len(g)}), include_groups=False)
    circuits = ext.groupby("session_key").circuit_short_name.first()
    per_race.insert(0, "circuit", circuits.loc[per_race.index])
    per_race.to_csv(OUT / "per_race.csv")
    # prediction ranges: sequential split-conformal, calibrated on the frozen config's development
    # walk-forward residuals plus only the 2026 races that started earlier
    import intervals as I
    dev_pred = pd.read_parquet(HERE / "dev" / f"{recipe['dev_config']}.parquet")
    dev_pred = dev_pred.loc[~dev_pred.session_key.isin(ext.session_key.unique())]
    both_pred = pd.concat([dev_pred[["row_id", "session_key", "target_lap_time", "prediction"]],
                           wf[["row_id", "session_key", "target_lap_time", "prediction"]]], ignore_index=True)
    both_feat = pd.concat([orig[["row_id", "prior_clean_std_5", "interval"]], ext[["row_id", "prior_clean_std_5", "interval"]]])
    order = [r for r in L.race_order(orig) if r in set(dev_pred.session_key)] + [r for r, _ in targets]
    iv = I.sequential_intervals(both_pred, both_feat, order, n_bins=recipe["interval_bins"], window_races=None)
    iv = iv.loc[iv.session_key.isin([r for r, _ in targets])]
    interval_result = {"targets_with_intervals": len(iv), **I.interval_report(iv)}
    iv.to_parquet(OUT / "intervals.parquet", index=False)
    wf_beats_all = all(table["v4_walkforward"]["mae"] < table[r]["mae"] for r in L.REFERENCES)
    ci = contrasts[f"v4_walkforward - {ref}"]["race_bootstrap_95"]
    decision = "improvement established" if wf_beats_all and ci[1] < 0 else "no established gain"
    receipt = {**identity, "completed_utc": pd.Timestamp.now("UTC").isoformat(),
               "elapsed_s": round(time.perf_counter() - t, 1), "targets": len(df), "races": len(targets),
               "metrics": table, "contrasts": contrasts, "decision_rule_reference": ref,
               "decision": decision, "intervals": interval_result,
               "predictions_sha256": sha(OUT / "predictions.parquet")}
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(pd.DataFrame(table).T.round(4).to_string())
    print(json.dumps({k: {"diff": round(v["mae_diff"], 4), "ci": [round(x, 4) for x in v["race_bootstrap_95"]]}
                      for k, v in contrasts.items() if k.startswith("v4_walkforward")}, indent=1))
    print("DECISION:", decision)
    print("INTERVALS:", json.dumps(interval_result))
    print(per_race.round(3).to_string())


if __name__ == "__main__":
    main()
