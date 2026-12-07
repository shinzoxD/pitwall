"""Second stage: correct a frozen model's next-lap forecast with that driver's own recent forecast misses.

Causal: the miss on an earlier lap = (its lap time - the forecast made for it), both known once that lap
ended, which is at or before the current lap's start. Stage-2 parameters for race r are fitted only on the
walk-forward predictions of races before r (expanding window), so every evaluated race is out of sample.

    python v4/stage2_dev.py [base_column]      base: cb10 (V10C) | v9e3
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v10  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE / "dev_v5"
BASE = sys.argv[1] if len(sys.argv) > 1 else "cb10"


def load():
    d = pd.read_parquet(D / "mlp_v8.parquet")[["row_id", "session_key", "target_lap_time", "prediction"]].rename(
        columns={"prediction": "mlp8"})
    for name, f in [("cb9", "rc_it1400.parquet"), ("hgb9", "hgb_v9.parquet"), ("cb10", "v10c_cb_v10.parquet")]:
        d = d.merge(pd.read_parquet(D / f)[["row_id", "prediction"]].rename(columns={"prediction": name}), on="row_id")
    d["v9e3"] = .375 * d.cb9 + .375 * d.hgb9 + .25 * d.mlp8
    feat = pd.concat([v10.build_v10(L.ORIGINAL, "original"), v10.build_v10(L.EXTERNAL, "external2026")],
                     ignore_index=True)
    cols = ["row_id", "driver_number", "lap_number", "stint_lap", "laps_since_clean", "prediction_time",
            "since_caution_end", "ahead_gap_s", "session_date", "label_available_at"]
    d = d.merge(feat[cols], on="row_id")
    return d


def add_memory(d, base):
    """Misses of this driver's earlier target laps whose label was PUBLISHED at or before this row's
    prediction time (same rule as every other feature: label_available_at <= prediction_time)."""
    d = d.sort_values(["session_key", "driver_number", "lap_number"]).reset_index(drop=True)
    d["miss"] = d.target_lap_time - d[base]
    pt = L._secs(d.prediction_time)
    la = L._secs(d.label_available_at)
    m1, m2, gap1, st1, mew = (np.full(len(d), np.nan) for _ in range(5))
    for _, idx in d.groupby(["session_key", "driver_number"]).indices.items():
        idx = np.sort(idx)
        lab = la[idx]
        miss = d.miss.to_numpy()[idx]
        lapn = d.lap_number.to_numpy()[idx]
        stl = d.stint_lap.to_numpy()[idx]
        ew = np.full(len(idx), np.nan)  # ewm of misses up to and including position j
        acc = np.nan
        for j in range(len(idx)):
            acc = miss[j] if np.isnan(acc) else .3 * miss[j] + .7 * acc
            ew[j] = acc
        for j in range(len(idx)):
            # earlier rows (positions < j) published by this row's prediction time
            avail = np.flatnonzero(lab[:j] <= pt[idx[j]] + 1e-9)
            if not len(avail):
                continue
            a = avail[-1]
            m1[idx[j]] = miss[a]
            gap1[idx[j]] = lapn[j] - lapn[a]
            st1[idx[j]] = (stl[j] - stl[a]) == (lapn[j] - lapn[a])
            mew[idx[j]] = ew[a]
            if len(avail) > 1:
                m2[idx[j]] = miss[avail[-2]]
    d["m1"], d["m2"], d["lap_gap1"], d["mew"] = m1, m2, gap1, mew
    d["same_stint1"] = st1 == 1
    return d


def correction(train, test, kind):
    """Return a correction vector for the test rows using parameters fitted on train rows."""
    if kind == "k_m1":  # p + k * m1 (only when previous target lap was the previous lap, same stint)
        ks = np.linspace(0, .6, 31)
        def apply(df, k):
            ok = df.lap_gap1.eq(1) & df.same_stint1
            return np.where(ok, k * df.m1.fillna(0), 0.)
        best = min(ks, key=lambda k: (train.target_lap_time - train.base - apply(train, k)).abs().mean())
        return apply(test, best), {"k": float(best)}
    if kind == "k_m1_any":
        ks = np.linspace(0, .6, 31)
        def apply(df, k):
            return k * df.m1.fillna(0).to_numpy()
        best = min(ks, key=lambda k: (train.target_lap_time - train.base - apply(train, k)).abs().mean())
        return apply(test, best), {"k": float(best)}
    if kind == "k_m1_ew":  # p + a*m1 + b*mew
        grid = [(a, b) for a in np.linspace(0, .5, 11) for b in np.linspace(0, .5, 11)]
        def apply(df, ab):
            ok = df.lap_gap1.eq(1) & df.same_stint1
            return np.where(ok, ab[0] * df.m1.fillna(0), 0.) + ab[1] * df.mew.fillna(0).to_numpy()
        best = min(grid, key=lambda ab: (train.target_lap_time - train.base - apply(train, ab)).abs().mean())
        return apply(test, best), {"ab": [float(x) for x in best]}
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        X = ["m1", "m2", "mew", "lap_gap1", "stint_lap", "laps_since_clean", "since_caution_end", "ahead_gap_s"]
        y = train.target_lap_time - train.base
        m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, learning_rate=.05, max_leaf_nodes=15,
                                          min_samples_leaf=200, random_state=0)
        m.fit(train[X].astype(float), y)
        return m.predict(test[X].astype(float)), {}
    raise ValueError(kind)


def boot(d, a, b, n=10000, seed=0):
    g = pd.DataFrame({"r": d.session_key, "ea": (d.target_lap_time - d[a]).abs(),
                      "eb": (d.target_lap_time - d[b]).abs()}).groupby("r").agg(sa=("ea", "sum"), sb=("eb", "sum"),
                                                                                 n=("ea", "size"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n, len(g)))
    diff = (g.sa.to_numpy()[idx].sum(1) - g.sb.to_numpy()[idx].sum(1)) / g.n.to_numpy()[idx].sum(1)
    return (round(float((g.sa.sum() - g.sb.sum()) / g.n.sum()), 5), np.percentile(diff, [2.5, 97.5]).round(4).tolist(),
            f"{int(((g.sa / g.n) < (g.sb / g.n)).sum())}/{len(g)}")


def main():
    d = add_memory(load(), BASE)
    d["base"] = d[BASE]
    order = d.groupby("session_key").session_date.min().sort_values().index.tolist()
    kinds = ["k_m1", "k_m1_any", "k_m1_ew", "hgb"]
    MIN_TRAIN = 5  # races of stage-2 history before a race is corrected; earlier races get no correction
    out = {k: np.zeros(len(d)) for k in kinds}
    params = {k: [] for k in kinds}
    pos = {sk: np.flatnonzero(d.session_key.to_numpy() == sk) for sk in order}
    for i, sk in enumerate(order):
        if i < MIN_TRAIN:
            continue
        tr = d.loc[d.session_key.isin(order[:i])]
        te = d.iloc[pos[sk]]
        for k in kinds:
            c, p = correction(tr, te, k)
            out[k][pos[sk]] = c
            params[k].append(p)
    ev = d.loc[d.session_key.isin(order[MIN_TRAIN:])].copy()
    is26 = ev.session_key > 11000
    print(f"base {BASE}; evaluated races {ev.session_key.nunique()} rows {len(ev)}")
    print(f"  {BASE:10s} all {(ev.target_lap_time - ev.base).abs().mean():.5f}  "
          f"2024-25 {(ev.target_lap_time - ev.base)[~is26].abs().mean():.5f}  2026 {(ev.target_lap_time - ev.base)[is26].abs().mean():.5f}")
    res = {}
    for k in kinds:
        col = f"s2_{k}"
        d[col] = d.base + out[k]
        ev[col] = d.loc[ev.index, col]
        e = (ev.target_lap_time - ev[col]).abs()
        res[k] = {"all": round(e.mean(), 5), "2024-25": round(e[~is26].mean(), 5), "2026": round(e[is26].mean(), 5),
                  "boot_all": boot(ev, col, "base"), "boot_2026": boot(ev.loc[is26], col, "base"),
                  "last_params": params[k][-1] if params[k] else None}
        print(f"  {col:12s}", json.dumps(res[k]))
    d[["row_id", "session_key", "target_lap_time", "base", *[f"s2_{k}" for k in kinds]]].to_parquet(
        D / f"stage2_{BASE}.parquet", index=False)
    (D / f"stage2_{BASE}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
