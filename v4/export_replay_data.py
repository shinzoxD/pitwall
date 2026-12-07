"""Export the data behind the Las Vegas 2026 replay page (preview data) to one JSON file.

    python v4/export_replay_data.py <out.json> [sim_config_name]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import racesim as R  # noqa: E402
import strategy as S  # noqa: E402
import strategy_tool as ST  # noqa: E402

KEY = 11420
out_path = Path(sys.argv[1])
sim_cfg = sys.argv[2] if len(sys.argv) > 2 else None
P = HERE / "late2026_preview"
pred = pd.read_parquet(P / "frozen_recipe_v9e3" / f"{KEY}_predictions.parquet")
rng = pd.read_parquet(P / "frozen_recipe_v9e3" / f"{KEY}_ranges.parquet")
pred = pred.merge(rng, on="row_id", how="left")
pred["driver_number"] = pd.to_numeric(pred.driver_number).astype(int)
pred["lap_number"] = pd.to_numeric(pred.lap_number).astype(int)
laps = pd.read_parquet(HERE / "preview" / str(KEY) / "laps.parquet")
total = int(laps.lap_number.max())

drivers = {}
for d, g in laps.groupby("driver_number"):
    p = pred.loc[pred.driver_number.eq(int(d))].sort_values("lap_number")
    pits = g.loc[g.is_pit_in_lap.astype("boolean").fillna(False), "lap_number"].astype(int).tolist()
    stints = (g.sort_values("lap_number").groupby("stint_number")
              .agg(first=("lap_number", "min"), last=("lap_number", "max"), compound=("compound", "first"))
              .reset_index(drop=True).to_dict("records"))
    drivers[str(int(d))] = {
        "laps": [[int(r.lap_number), round(float(r.target_lap_time), 3), round(float(r.prediction), 3),
                  round(float(r.last_clean), 3),
                  None if pd.isna(r.lower80) else round(float(r.lower80), 3),
                  None if pd.isna(r.upper80) else round(float(r.upper80), 3)] for r in p.itertuples()],
        "pits": pits,
        "stints": [{"from": int(s["first"]), "to": int(s["last"]), "compound": str(s["compound"])} for s in stints],
        "mae": round(float((p.target_lap_time - p.prediction).abs().mean()), 3) if len(p) else None,
        "mae_last": round(float((p.target_lap_time - p.last_clean).abs().mean()), 3) if len(p) else None,
        "n": int(len(p)),
    }
lead = laps.groupby("lap_number").is_neutralized.max().astype("boolean").fillna(False)
caution = [int(k) for k, v in lead.items() if v]
inside = (pred.target_lap_time >= pred.lower80) & (pred.target_lap_time <= pred.upper80)
summary = {
    "laps_scored": int(len(pred)), "drivers": int(pred.driver_number.nunique()), "race_laps": total,
    "mae_model": round(float((pred.target_lap_time - pred.prediction).abs().mean()), 3),
    "mae_last": round(float((pred.target_lap_time - pred.last_clean).abs().mean()), 3),
    "share_better": round(float(((pred.target_lap_time - pred.prediction).abs()
                                 < (pred.target_lap_time - pred.last_clean).abs()).mean()), 3),
    "range80_hit": round(float(inside[pred.lower80.notna()].mean()), 3),
    "v8e3": 0.4757, "v4": 0.4837,
}
strategy = ST.plan(KEY, 0.35, 1)
sim = None
if sim_cfg:
    raw = S.load_raw()
    race = raw.loc[raw.session_key.eq(KEY)]
    date = pd.Timestamp(race.session_date.iloc[0])
    date = date if date.tzinfo else date.tz_localize("UTC")
    params = {**R.estimate_params(raw, date, race.circuit_short_name.iloc[0], True), **R.CONFIGS[sim_cfg]}
    start = pd.to_datetime(race.date_start, utc=True)
    act = R.actual_result(race)
    sim = []
    for frac in (0.25, 0.5, 0.75):
        T = start.min() + (start.max() - start.min()) * frac
        st = R.freeze_state(race, T)
        pos = R.simulate(st, total, params, n=1000, seed=1)
        st["now"] = np.arange(1, len(st) + 1)
        st["exp"] = pos.mean(axis=0)
        st["p_win"], st["p_pod"], st["p_pts"] = (pos == 1).mean(0), (pos <= 3).mean(0), (pos <= 10).mean(0)
        m = st.merge(act, on="driver_number", how="left").sort_values("exp")
        sim.append({"frac": frac, "lap": int(st.lap.max()), "cars": [
            {"d": int(r.driver_number), "now": int(r.now), "exp": round(float(r.exp), 2), "win": round(float(r.p_win), 3),
             "pod": round(float(r.p_pod), 3), "pts": round(float(r.p_pts), 3),
             "final": None if pd.isna(r.final_pos) else int(r.final_pos)} for r in m.itertuples()]})
dd = sorted((HERE.parent / "artifacts/datasets/drivers-v9/raw").glob("*/drivers.json"), key=lambda f: int(f.parent.name))[-1]
names = {str(d["driver_number"]): {"code": d.get("name_acronym"), "team": d.get("team_name")}
         for d in json.loads(dd.read_text(encoding="utf-8"))}
out_path.write_text(json.dumps({"names": names, "summary": summary, "caution_laps": caution, "drivers": drivers,
                                "strategy": strategy, "sim": sim}, default=float), encoding="utf-8")
print("wrote", out_path, out_path.stat().st_size, "bytes")
