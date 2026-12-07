"""Pit-stop time loss: (in-lap + out-lap) - 2 x the driver's clean pace before the stop.

Pace reference = median of the driver's last five clean laps published before the in-lap
started (causal). Stops under safety car / VSC / red flag are separated (neutralized in- or
out-lap), because their cost is very different. Walk-forward evaluation of simple estimators:
  * global median of all earlier green stops
  * per-circuit median of earlier green stops (fallback: global)
  * per-circuit, shrunk toward global with k pseudo-stops
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
from pitwall_bench.forecast import _bool, _clean  # noqa: E402


def stops(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    data["date_start"] = pd.to_datetime(data.date_start, utc=True)
    data["avail"] = pd.to_datetime(data.available_at, utc=True)
    out = []
    for (sk, d), g in data.groupby(["session_key", "driver_number"]):
        recs = g.sort_values("lap_number").to_dict("records")
        by_lap = {r["lap_number"]: r for r in recs}
        for r in recs:
            if not _bool(r.get("is_pit_in_lap")):
                continue
            nxt = by_lap.get(r["lap_number"] + 1)
            if nxt is None or not _bool(nxt.get("is_pit_out_lap")):
                continue
            if pd.isna(r["lap_duration"]) or pd.isna(nxt["lap_duration"]):
                continue
            hist = [h for h in recs if h["lap_number"] < r["lap_number"] and pd.notna(h["avail"])
                    and h["avail"] <= r["date_start"] and _clean(h)]
            if len(hist) < 3:
                continue
            pace = float(np.median([h["lap_duration"] for h in hist[-5:]]))
            neutral = _bool(r.get("is_neutralized")) or _bool(nxt.get("is_neutralized"))
            out.append({"session_key": sk, "driver_number": d, "lap_number": r["lap_number"],
                        "circuit": r["circuit_short_name"], "year": r["year"], "session_date": r["session_date"],
                        "loss": float(r["lap_duration"] + nxt["lap_duration"] - 2 * pace), "neutralized": neutral,
                        "compound_from": r.get("compound"), "compound_to": nxt.get("compound")})
    return pd.DataFrame(out)


if __name__ == "__main__":
    raw = pd.concat([pd.read_parquet(L.ORIGINAL), pd.read_parquet(L.EXTERNAL)], ignore_index=True)
    s = stops(raw)
    s["session_date"] = pd.to_datetime(s.session_date, utc=True)
    s.to_parquet(Path(__file__).parent / "dev_v5" / "pit_stops.parquet", index=False)
    print("stops:", len(s), "green:", int((~s.neutralized).sum()), "neutralized:", int(s.neutralized.sum()))
    print(s.loc[~s.neutralized].groupby("year").loss.describe().round(2).to_string())
    green = s.loc[~s.neutralized & s.loss.between(5, 60)].copy()
    races = list(green.groupby("session_key").session_date.min().sort_values().index)
    rows = []
    for r in races[20:]:
        te = green.loc[green.session_key.eq(r)]
        tr = green.loc[green.session_date < te.session_date.min()]
        glob = tr.loss.median()
        circ = tr.loc[tr.circuit.eq(te.circuit.iloc[0]), "loss"]
        for k in (0, 3, 10):
            est = glob if circ.empty else (circ.sum() + k * glob) / (len(circ) + k) if k else circ.median()
            if k:  # shrink the circuit MEDIAN toward global median
                est = glob if circ.empty else (len(circ) * circ.median() + k * glob) / (len(circ) + k)
            rows.append({"race": r, "k": k, "mae": float((te.loss - est).abs().mean()), "n": len(te)})
        rows.append({"race": r, "k": "global", "mae": float((te.loss - glob).abs().mean()), "n": len(te)})
    res = pd.DataFrame(rows)
    w = res.groupby("k").apply(lambda g: np.average(g.mae, weights=g.n), include_groups=False)
    print("walk-forward MAE of pit-loss estimate (green stops, s):", w.round(3).to_dict())
    latest = green.groupby("circuit").agg(n=("loss", "size"), median_loss=("loss", "median"),
                                          p25=("loss", lambda v: v.quantile(.25)), p75=("loss", lambda v: v.quantile(.75)))
    latest.round(2).to_csv(Path(__file__).parent / "pit_loss_by_circuit.csv")
    print(latest.sort_values("median_loss").round(2).to_string())
