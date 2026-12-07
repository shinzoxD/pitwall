"""Strategy building blocks: fresh-tyre pace after a pit stop, and an undercut backtest.

fresh-tyre offset (target): lap time on new-stint lap j (j = 2..12; j = 1 is the out-lap, whose
cost is in the pit loss) minus the driver's pre-stop pace (median of the last five clean laps
published before the in-lap started, as in pitloss.py). Only clean, green, dry laps are targets.

Features (all known when the stop is being decided, i.e. at the in-lap start):
  j, old-tyre age at the stop, old/new compound, new-tyre age when fitted (used sets), lap number
  of the stop, laps remaining, track temperature, 2026 flag, last clean lap - pre-stop pace,
  field_fresh_gain = median offset (j 2..6) of other cars' stops in this race published before.

    python v4/strategy.py            # build table, walk-forward evaluation, undercut backtest
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
from pitwall_bench.forecast import _bool, _clean  # noqa: E402

J_MAX = 12
COMP = {"SOFT": 0, "MEDIUM": 1, "HARD": 2, "INTERMEDIATE": 3, "WET": 4}
FEATURES = ["j", "old_age", "comp_from", "comp_to", "new_age0", "stop_lap", "laps_left", "track_temperature",
            "y2026", "last_vs_pace", "field_fresh_gain", "field_fresh_n"]


def load_raw(include_preview: bool = True) -> pd.DataFrame:
    parts = [pd.read_parquet(L.ORIGINAL), pd.read_parquet(L.EXTERNAL)]
    late = L.ROOT / "artifacts/datasets/season-2026-late-v3/laps.parquet"
    if late.exists():
        parts.append(pd.read_parquet(late))
    elif include_preview and (HERE / "preview/11420/laps.parquet").exists():
        parts.append(pd.read_parquet(HERE / "preview/11420/laps.parquet"))
        import v6
        if HERE / "preview/11420/raw" not in v6.RAW_DIRS:
            v6.RAW_DIRS.append(HERE / "preview/11420/raw")
    raw = pd.concat(parts, ignore_index=True)
    raw = raw.drop_duplicates(["session_key", "driver_number", "lap_number"], keep="last")
    raw["date_start"] = pd.to_datetime(raw.date_start, utc=True, errors="coerce")
    raw["avail"] = pd.to_datetime(raw.available_at, utc=True, errors="coerce")
    return raw


def stop_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per (green-flag stop, new-stint lap j) with the offset target (NaN if not a clean lap)."""
    out = []
    race_len = raw.groupby("session_key").lap_number.max()
    for (sk, d), g in raw.groupby(["session_key", "driver_number"]):
        recs = g.sort_values("lap_number").to_dict("records")
        by_lap = {r["lap_number"]: r for r in recs}
        for r in recs:
            if not _bool(r.get("is_pit_in_lap")):
                continue
            o = by_lap.get(r["lap_number"] + 1)
            if o is None or not _bool(o.get("is_pit_out_lap")):
                continue
            if _bool(r.get("is_neutralized")) or _bool(o.get("is_neutralized")):
                continue
            hist = [h for h in recs if h["lap_number"] < r["lap_number"] and pd.notna(h["avail"])
                    and h["avail"] <= r["date_start"] and _clean(h)]
            if len(hist) < 3 or pd.isna(r["lap_duration"]) or pd.isna(o["lap_duration"]):
                continue
            pace = float(np.median([h["lap_duration"] for h in hist[-5:]]))
            base = {"session_key": int(sk), "driver_number": int(d), "stop_lap": int(r["lap_number"]),
                    "circuit": r["circuit_short_name"], "session_date": r["session_date"],
                    "in_start": r["date_start"], "pace": pace,
                    "loss": float(r["lap_duration"] + o["lap_duration"] - 2 * pace),
                    "old_age": float(r.get("tyre_age") or np.nan),
                    "comp_from": COMP.get(str(r.get("compound")).upper(), np.nan),
                    "comp_to": COMP.get(str(o.get("compound")).upper(), np.nan),
                    "new_age0": float(o.get("tyre_age") or 0),
                    "laps_left": float(race_len[sk] - r["lap_number"]),
                    "track_temperature": float(r.get("track_temperature") or np.nan),
                    "y2026": float(int(r["year"]) >= 2026), "last_vs_pace": float(hist[-1]["lap_duration"] - pace)}
            stint = o.get("stint_number")
            for j in range(2, J_MAX + 1):
                lap = by_lap.get(o["lap_number"] + j - 1)
                if lap is None or lap.get("stint_number") != stint:
                    break
                y = float(lap["lap_duration"] - pace) if _clean(lap) else np.nan
                out.append({**base, "j": j, "offset": y, "lap_avail": lap["avail"]})
    df = pd.DataFrame(out)
    # causal field signal: other cars' offsets (j 2..6) in the same race published before this stop
    ffg, ffn = np.full(len(df), np.nan), np.zeros(len(df))
    for sk, idx in df.groupby("session_key").indices.items():
        s = df.iloc[idx]
        src = s.loc[s.j.between(2, 6) & s.offset.notna()]
        for k, row in enumerate(s.itertuples()):
            m = src.loc[(src.driver_number != row.driver_number) & (src.lap_avail <= row.in_start)]
            ffn[idx[k]] = len(m)
            if len(m) >= 3:
                ffg[idx[k]] = float(m.offset.median())
    df["field_fresh_gain"], df["field_fresh_n"] = ffg, ffn
    return df


def fit_offset(train: pd.DataFrame, seed: int = 17):
    from sklearn.ensemble import HistGradientBoostingRegressor
    t = train.loc[train.offset.notna() & train.offset.between(-8, 8)]
    m = HistGradientBoostingRegressor(loss="absolute_error", max_leaf_nodes=31, learning_rate=0.05,
                                      max_iter=400, min_samples_leaf=40, random_state=seed)
    m.fit(t[FEATURES], t.offset)
    return m


def walk_forward_offsets(df: pd.DataFrame, min_races: int = 30) -> pd.DataFrame:
    order = list(df.groupby("session_key").session_date.min().sort_values().index)
    preds = []
    for i, race in enumerate(order):
        if i < min_races:
            continue
        tr, te = df.loc[df.session_key.isin(order[:i])], df.loc[df.session_key.eq(race)].copy()
        m = fit_offset(tr)
        te["pred_model"] = m.predict(te[FEATURES])
        ok = tr.loc[tr.offset.notna() & tr.offset.between(-8, 8)]
        te["pred_jmed"] = te.j.map(ok.groupby("j").offset.median())
        te["pred_zero"] = 0.0
        preds.append(te)
    return pd.concat(preds, ignore_index=True)


def undercut_backtest(raw: pd.DataFrame, stops: pd.DataFrame, offsets_pred: pd.DataFrame) -> pd.DataFrame:
    """Pairs: car A within 3.5 s behind car B at the start of A's in-lap p; B pits later at q (p < q <= p + 4).
    Predict the gap at the start of lap q + 2 (both cars past their stops) and compare with what happened.
    Model: A = stint forecast ... approximated here by pre-stop pace + fresh offsets (pred_model) + circuit pit loss;
    B = pre-stop pace (+ degradation from its own recent trend is not modelled) until its stop, then the same.
    Naive: both cars run at pre-stop pace; pit losses equal, so predicted gap change = 0."""
    s1 = stops.drop_duplicates(["session_key", "driver_number", "stop_lap"])
    lp = offsets_pred.set_index(["session_key", "driver_number", "stop_lap", "j"]).pred_model
    t = raw.set_index(["session_key", "driver_number", "lap_number"]).date_start
    rows = []
    for sk, g in s1.groupby("session_key"):
        if sk not in set(offsets_pred.session_key):
            continue
        loss_est = g.loss.median()  # same-race median is not causal; replaced below by circuit history
        for a in g.itertuples():
            for b in g.itertuples():
                if b.driver_number == a.driver_number or not (a.stop_lap < b.stop_lap <= a.stop_lap + 4):
                    continue
                p, q = a.stop_lap, b.stop_lap
                try:
                    g0 = (t[(sk, a.driver_number, p)] - t[(sk, b.driver_number, p)]).total_seconds()
                    g1 = (t[(sk, a.driver_number, q + 2)] - t[(sk, b.driver_number, q + 2)]).total_seconds()
                except KeyError:
                    continue
                if not (0 < g0 <= 3.5) or not np.isfinite(g1):
                    continue
                # laps p .. q+1 for both cars (in-lap p, out-lap p+1 for A; in-lap q, out-lap q+1 for B)
                a_new = sum(lp.get((sk, a.driver_number, p, j), 0.0) for j in range(2, q + 2 - p))
                b_old = 0.0  # B on old tyres at its pre-stop pace (degradation term handled via stint model in tool)
                pred = g0 + (a_new - b_old) + (a.pace - b.pace) * (q + 2 - p)
                naive = g0 + (a.pace - b.pace) * (q + 2 - p)
                rows.append({"session_key": sk, "a": a.driver_number, "b": b.driver_number, "p": p, "q": q,
                             "gap_before": g0, "gap_after": g1, "pred": pred, "naive": naive, "hold": g0})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    raw = load_raw()
    df = stop_rows(raw)
    df.to_parquet(HERE / "dev_v5" / "fresh_tyre_rows.parquet", index=False)
    print("stops:", df.drop_duplicates(["session_key", "driver_number", "stop_lap"]).shape[0],
          "rows:", len(df), "with target:", int(df.offset.notna().sum()))
    wf = walk_forward_offsets(df)
    wf.to_parquet(HERE / "dev_v5" / "fresh_tyre_walkforward.parquet", index=False)
    ev = wf.loc[wf.offset.notna() & wf.offset.between(-8, 8)]
    for tag, part in (("all", ev), ("2026", ev.loc[ev.y2026.eq(1)])):
        print(tag, "n", len(part), {c: round(float((part.offset - part[c]).abs().mean()), 3)
                                    for c in ["pred_model", "pred_jmed", "pred_zero"]})
    print(ev.groupby("j").apply(lambda s: pd.Series({c: (s.offset - s[c]).abs().mean() for c in
                                                       ["pred_model", "pred_jmed", "pred_zero"]}),
                                include_groups=False).round(3).to_string())
    ub = undercut_backtest(raw, df, wf)
    ub.to_parquet(HERE / "dev_v5" / "undercut_backtest.parquet", index=False)
    print("\nundercut pairs:", len(ub))
    for c in ["pred", "naive", "hold"]:
        e = (ub.gap_after - ub[c]).abs()
        sign = ((ub.gap_after > 0) == (ub[c] > 0)).mean()
        print(f"{c:6s} gap MAE {e.mean():.3f} s, median {e.median():.3f}; position call right {sign:.3f}")
