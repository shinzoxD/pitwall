"""Pit-stop helper: freeze a race at a moment and compare pit timings for one driver.

    python v4/strategy_tool.py <session_key> <fraction_of_race> <driver_number> [--json out.json]

For pitting k laps from now (k = 0..5), total time over the next 12 laps:
  old-tyre laps         production stint model (1..10 laps ahead on current tyres)
  in-lap + out-lap      2 x old-tyre pace at that lap + circuit pit loss (pit_loss_by_circuit.csv)
  new-tyre laps j>=2    old-tyre pace at the stop + typical fresh-tyre gain on new-stint lap j
                        (median over all earlier green stops; backtest: beats a fitted model on 2026)
Also: where the driver would rejoin if pitting now, and an undercut check on the car ahead.
Backtest of the undercut call (270 real cases, 2024-26): right 72% vs 67% for a naive calculator.
Traffic after the stop and the spread of individual stop times (+-1 s typical) are not modelled.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import predictor as P  # noqa: E402
import strategy as S  # noqa: E402
import v4lib as L  # noqa: E402
from pitwall_bench.forecast import _clean  # noqa: E402

WINDOW, KMAX = 12, 5
HIDE = ["lap_duration", "lap_end_time", "available_at", "is_pit_in_lap", "is_neutralized", "is_clean_target",
        "is_valid_duration", "is_control_release_uncertain_lap"]


def freeze(race: pd.DataFrame, frac: float):
    start = pd.to_datetime(race.date_start, utc=True)
    avail = pd.to_datetime(race.available_at, utc=True)
    T = start.min() + (start.max() - start.min()) * frac
    published, in_progress = avail <= T, (start <= T) & (avail > T)
    cur = race.loc[in_progress].sort_values("lap_number").groupby("driver_number").head(1).index
    live = pd.concat([race.loc[published], race.loc[cur].assign(**{c: np.nan for c in HIDE})])
    for c in ["is_pit_in_lap", "is_neutralized", "is_clean_target"]:
        live[c] = live[c].astype("boolean")
    return live, T


def fresh_gain_table(before: pd.Timestamp) -> pd.Series:
    rows = pd.read_parquet(HERE / "dev_v5" / "fresh_tyre_rows.parquet")
    rows = rows.loc[pd.to_datetime(rows.session_date, utc=True) < before]
    ok = rows.loc[rows.offset.notna() & rows.offset.between(-8, 8)]
    return ok.groupby("j").offset.median()


def running_order(live: pd.DataFrame) -> pd.DataFrame:
    """Latest line crossing per car: laps started and time of that crossing; gaps from crossing times."""
    lv = live.copy()
    lv["date_start"] = pd.to_datetime(lv.date_start, utc=True)
    last = lv.sort_values("lap_number").groupby("driver_number").tail(1)[["driver_number", "lap_number", "date_start",
                                                                          "compound", "tyre_age"]]
    cross = lv.set_index(["driver_number", "lap_number"]).date_start
    lead_lap = int(last.lap_number.max())
    leader_t = {lap: t for (d, lap), t in cross.items()}  # earliest crossing per lap
    for (d, lap), t in cross.items():
        if t < leader_t[lap]:
            leader_t[lap] = t
    last["gap_to_leader"] = [(r.date_start - leader_t[r.lap_number]).total_seconds()
                             + (lead_lap - r.lap_number) * 1e3 for r in last.itertuples()]
    return last.sort_values("gap_to_leader").reset_index(drop=True).assign(position=lambda x: x.index + 1)


def plan(session_key: int, frac: float, driver: int, model_dir: Path | None = None) -> dict:
    raw = S.load_raw()
    race = raw.loc[raw.session_key.eq(session_key)].drop(columns=["avail"]).copy()
    live, T = freeze(race, frac)
    model_dir = model_dir or HERE / "models" / "v9e3"
    model = P.V4Predictor.load(model_dir / "next_lap")
    stint = model.predict_stint(live, model_dir / "stint", laps_ahead=10)
    gain = fresh_gain_table(pd.Timestamp(race.session_date.iloc[0]).tz_convert("UTC")
                            if pd.Timestamp(race.session_date.iloc[0]).tzinfo else
                            pd.Timestamp(race.session_date.iloc[0], tz="UTC"))
    loss_tab = pd.read_csv(HERE / "pit_loss_by_circuit.csv").set_index("circuit")
    circuit = race.circuit_short_name.iloc[0]
    loss = float(loss_tab.median_loss.get(circuit, loss_tab.median_loss.median()))
    order = running_order(live)
    total_laps = int(race.lap_number.max())
    # safety car / VSC now? (a car's latest published lap, published in the last 2 minutes, was neutralized)
    pub = live.loc[live.lap_duration.notna()].copy()
    pub["avail"] = pd.to_datetime(pub.available_at, utc=True)
    recent = pub.loc[pub.avail >= T - pd.Timedelta(seconds=120)]
    neutral_now = bool(recent.is_neutralized.astype("boolean").fillna(False).any())
    # stop under SC/VSC/yellow: loss relative to cars staying out on the same laps (sc_pitloss.py),
    # as a ratio of the circuit green loss; gaps compress at a restart, so positions are pessimistic then
    sc = pd.read_parquet(HERE / "dev_v5" / "sc_pit_stops.parquet")
    sc = sc.loc[pd.to_datetime(sc.session_date, utc=True) < T]
    gl = pd.read_csv(HERE / "pit_loss_by_circuit.csv").set_index("circuit").median_loss
    ratio = float((sc.loss_rel / sc.circuit.map(gl)).median()) if len(sc) >= 20 else 0.95
    loss_neutral = ratio * loss
    green_loss = loss

    def old_pace(d):
        s = stint.loc[stint.driver_number.astype(int).eq(d)].set_index("h").prediction
        return s.reindex(range(1, 11)).ffill().bfill()  # beyond 10 laps: hold the 10-lap value

    def option_time(d, k):
        o = old_pace(d)
        t = float(o.loc[1:k].sum()) if k else 0.0
        base = float(o.loc[min(k + 1, 10)])
        t += 2 * base + (loss_neutral if (neutral_now and k == 0) else green_loss)
        for j in range(2, WINDOW - k):
            t += base + float(gain.get(min(j, gain.index.max()), 0.0))
        return t

    me = order.loc[order.driver_number.astype(int).eq(driver)].iloc[0]
    laps_left = total_laps - int(me.lap_number) + 1
    options = [{"pit_in_laps": k, "pit_lap": int(me.lap_number) + k, "time_12_laps": option_time(driver, k)}
               for k in range(0, KMAX + 1) if k + 2 <= min(WINDOW, laps_left)]
    best = min(o["time_12_laps"] for o in options) if options else np.nan
    for o in options:
        o["vs_best_s"] = o["time_12_laps"] - best
    # rejoin if pitting now: cars whose gap to the leader lies within our gap + loss (same lap or lapped)
    my_gap = float(me.gap_to_leader)
    loss_now = loss_neutral if neutral_now else green_loss
    after = my_gap + loss_now
    others = order.loc[~order.driver_number.astype(int).eq(driver)]
    rejoin_pos = int((others.gap_to_leader < after).sum()) + 1
    ahead = others.loc[others.gap_to_leader < after].tail(1)
    behind = others.loc[others.gap_to_leader >= after].head(1)
    rejoin = {"position_now": int(me.position), "position_after_stop": rejoin_pos,
              "car_ahead_after": int(ahead.driver_number.iloc[0]) if len(ahead) else None,
              "gap_to_car_ahead_after_s": float(after - ahead.gap_to_leader.iloc[0]) if len(ahead) else None,
              "car_behind_after": int(behind.driver_number.iloc[0]) if len(behind) else None,
              "gap_to_car_behind_after_s": float(behind.gap_to_leader.iloc[0] - after) if len(behind) else None}
    # undercut on the car directly ahead now
    undercut = None
    front = others.loc[others.gap_to_leader < my_gap].tail(1)
    if len(front) and not neutral_now:  # under a safety car everyone stops cheaply: no undercut maths
        b = int(front.driver_number.iloc[0])
        g0 = my_gap - float(front.gap_to_leader.iloc[0])
        mine, theirs = old_pace(driver), old_pace(b)
        res = []
        for q in (1, 2, 3):  # rival pits q laps after us
            n = q + 2
            a_t = 2 * float(mine.loc[1]) + loss + sum(float(mine.loc[1]) + float(gain.get(j, 0.0)) for j in range(2, q + 2))
            b_t = float(theirs.loc[1:q].sum()) + 2 * float(theirs.loc[min(q + 1, 10)]) + loss
            gap_after = g0 + a_t - b_t
            res.append({"rival_pits_laps_later": q, "gap_after_both_stops_s": gap_after,
                        "verdict": "undercut works" if gap_after < -0.5 else
                        "too close to call" if gap_after < 0.5 else "undercut fails"})
        undercut = {"rival": b, "gap_now_s": g0, "scenarios": res}
    return {"session_key": session_key, "circuit": circuit, "moment_utc": T.isoformat(), "driver": driver,
            "lap": int(me.lap_number), "total_laps": total_laps, "compound": me.compound,
            "tyre_age": None if pd.isna(me.tyre_age) else float(me.tyre_age), "pit_loss_s": loss, "safety_car_now": neutral_now, "pit_loss_now_s": loss_now,
            "note": ("Safety car / VSC / yellow: the field will bunch up at the restart, so the rejoin position "
                     "shown is pessimistic; undercut check skipped.") if neutral_now else "",
            "options": options, "rejoin_if_pit_now": rejoin, "undercut_on_car_ahead": undercut}


if __name__ == "__main__":
    key, frac, drv = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    out = plan(key, frac, drv)
    print(f"{out['circuit']} lap {out['lap']}/{out['total_laps']}, car {drv} on {out['compound']} "
          f"(age {out['tyre_age']}), pit loss now {out['pit_loss_now_s']:.1f} s"
          + (" (SAFETY CAR / VSC)" if out["safety_car_now"] else ""))
    print(pd.DataFrame(out["options"]).round(2).to_string(index=False))
    print("rejoin if pitting now:", out["rejoin_if_pit_now"])
    print("undercut on car ahead:", json.dumps(out["undercut_on_car_ahead"], indent=1, default=float))
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(out, indent=1, default=float))
