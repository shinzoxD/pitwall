"""Monte Carlo race simulator: from a frozen moment to the flag, N runs, finishing-position odds.

Inputs are causal: what is published at the freeze moment, plus parameters estimated only from races
that started before this one (tyre degradation per compound, stint lengths, safety-car rate, pit losses,
fresh-tyre gain). The ML pace models are NOT used here, so the backtest on 2024-26 races is honest.

Per simulated lap: lap time = car base pace (median of its last 3 clean laps)
  + compound degradation slope x (tyre age - age at freeze) + fresh-tyre gain after a stop
  + noise (Laplace, scale from earlier races) ; cars within 1 s of the car ahead cannot pass unless
  they are PASS_DELTA s/lap faster ; pit stops at a sampled stint length (dry races need two
  compounds) ; safety cars start with the historical per-lap rate, bunch the field and make stops cheap.

    python v4/racesim.py backtest            # freeze 2024-26 races at 25/50/75 %, compare to baselines
    python v4/racesim.py <session_key> <fraction> [n_runs]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import strategy as S  # noqa: E402
from pitwall_bench.forecast import _bool, _clean  # noqa: E402

DRY = ["SOFT", "MEDIUM", "HARD"]
PASS_DELTA = 0.8
FOLLOW_GAP = 0.25
SC_LAPS = 4


# ---------------------------------------------------------------- parameters from earlier races
def estimate_params(raw: pd.DataFrame, before: pd.Timestamp, circuit: str, y2026: bool) -> dict:
    hist = raw.loc[pd.to_datetime(raw.session_date, utc=True) < before]
    era = hist.loc[(hist.year >= 2026) == y2026]
    if era.session_key.nunique() < 5:
        era = hist
    clean = era.loc[era.is_clean_target.astype("boolean").fillna(False)]
    slopes = {}
    for comp in DRY:
        s = []
        for _, g in clean.loc[clean.compound.eq(comp)].groupby(["session_key", "driver_number", "stint_number"]):
            if len(g) >= 8:
                x, y = g.tyre_age.to_numpy(float), g.lap_duration.to_numpy(float)
                if np.ptp(x) > 0:
                    s.append(np.polyfit(x, y, 1)[0])
        slopes[comp] = float(np.median(s)) if s else 0.03
    stints = era.groupby(["session_key", "driver_number", "stint_number"]).agg(
        comp=("compound", "first"), n=("lap_number", "size"), last=("lap_number", "max"))
    race_len = era.groupby("session_key").lap_number.max()
    stints["race_len"] = stints.index.get_level_values(0).map(race_len)
    full = stints.loc[stints["last"] < stints.race_len - 1]  # stints ended by a stop
    stint_len = {c: full.loc[full.comp.eq(c), "n"].to_numpy() for c in DRY}
    for c in DRY:
        if len(stint_len[c]) < 20:
            stint_len[c] = full.n.to_numpy()
    # next compound after a stop
    nxt = {}
    st = era.sort_values("lap_number").groupby(["session_key", "driver_number", "stint_number"]).compound.first()
    pairs = st.groupby(level=[0, 1]).apply(lambda s: list(zip(s.to_numpy()[:-1], s.to_numpy()[1:])))
    for c in DRY:
        to = [b for lst in pairs for a, b in lst if a == c and b in DRY]
        vals, cnt = np.unique(to, return_counts=True) if to else (np.array(DRY), np.ones(3))
        nxt[c] = (vals.tolist(), (cnt / cnt.sum()).tolist())
    # safety car / VSC starts per leader lap
    starts, laps = 0, 0
    for _, g in hist.groupby("session_key"):
        lead = g.groupby("lap_number").is_neutralized.max().astype("boolean").fillna(False).to_numpy()
        starts += int(np.sum(lead[1:] & ~lead[:-1]))
        laps += len(lead)
    sc_rate = starts / max(laps, 1)
    stops = pd.read_parquet(HERE / "dev_v5" / "pit_stops.parquet") if (HERE / "dev_v5/pit_stops.parquet").exists() else None
    loss_g, loss_n = 21.0, 12.0
    if stops is not None:
        s = stops.loc[pd.to_datetime(stops.session_date, utc=True) < before]
        g = s.loc[~s.neutralized & s.loss.between(5, 60)]
        circ = g.loc[g.circuit.eq(circuit), "loss"]
        loss_g = float((len(circ) * circ.median() + 10 * g.loss.median()) / (len(circ) + 10)) if len(circ) else float(g.loss.median())
        n = s.loc[s.neutralized & s.loss.between(-5, 60), "loss"]
        loss_n = float(n.median()) if len(n) >= 10 else 0.5 * loss_g
    rows = pd.read_parquet(HERE / "dev_v5" / "fresh_tyre_rows.parquet")
    rows = rows.loc[pd.to_datetime(rows.session_date, utc=True) < before]
    gain = rows.loc[rows.offset.notna() & rows.offset.between(-8, 8)].groupby("j").offset.median()
    # noise: lap-to-lap deviation of clean laps from the median of the previous 3 clean laps
    dev = []
    for _, g in clean.groupby(["session_key", "driver_number"]):
        y = g.sort_values("lap_number").lap_duration.to_numpy(float)
        if len(y) > 5:
            m = pd.Series(y).rolling(3).median().shift(1).to_numpy()
            dev.append(np.abs(y - m)[3:])
    noise = float(np.nanmedian(np.concatenate(dev))) / np.log(2) if dev else 0.4
    return {"slope": slopes, "stint_len": stint_len, "next": nxt, "sc_rate": sc_rate, "loss_green": loss_g,
            "loss_neutral": loss_n, "gain": gain, "noise": noise}


# ---------------------------------------------------------------- state at the freeze moment
def freeze_state(race: pd.DataFrame, T: pd.Timestamp) -> pd.DataFrame:
    r = race.copy()
    r["date_start"] = pd.to_datetime(r.date_start, utc=True)
    r["avail"] = pd.to_datetime(r.available_at, utc=True)
    started = r.loc[r.date_start <= T]
    last_start = started.date_start.max()
    rows = []
    for d, g in started.groupby("driver_number"):
        g = g.sort_values("lap_number")
        cur = g.iloc[-1]
        if (last_start - cur.date_start).total_seconds() > 300:  # not seen for 5 min: retired
            continue
        pub = g.loc[g.avail <= T]
        cl = pub.loc[pub.is_clean_target.astype("boolean").fillna(False)]
        if len(cl) < 2:
            cl = pub.loc[pub.lap_duration.notna()].tail(5)
        if cl.empty:
            continue
        used = set(g.compound.dropna().str.upper()) & set(DRY)
        rows.append({"driver_number": int(d), "lap": int(cur.lap_number), "t": cur.date_start,
                     "compound": str(cur.compound).upper(), "age": float(cur.tyre_age if pd.notna(cur.tyre_age) else 0),
                     "used": used, "stops": int(g.stint_number.max() - 1) if g.stint_number.notna().any() else 0,
                     "pace": float(cl.lap_duration.tail(3).median()), "pace8": float(cl.lap_duration.tail(8).median()),
                     "wet": not bool(g.is_dry.astype("boolean").fillna(True).iloc[-1])})
    st = pd.DataFrame(rows)
    if len(st) < 8:
        return pd.DataFrame()
    st["t"] = (st.t - st.t.min()).dt.total_seconds()
    # order at the freeze: more laps first, then earlier crossing
    return st.sort_values(["lap", "t"], ascending=[False, True]).reset_index(drop=True)


# ---------------------------------------------------------------- simulation
def simulate(st: pd.DataFrame, total_laps: int, P: dict, n: int = 400, seed: int = 0) -> np.ndarray:
    """Returns finishing positions [n, cars] (1 = winner) in the order of st rows."""
    rng = np.random.default_rng(seed)
    C = len(st)
    lead_lap = int(st.lap.max())
    laps_left = total_laps - lead_lap + 1
    t = np.tile(st.t.to_numpy(float), (n, 1))
    lap = np.tile(st.lap.to_numpy(int), (n, 1))
    mix, sd = P.get("pace_mix", 0.0), P.get("pace_sd", 0.0)
    pace0 = (1 - mix) * st.pace.to_numpy(float) + mix * st.pace8.to_numpy(float)
    shrink = P.get("shrink", 1.0)  # pull pace differences toward the field median (short windows overstate them)
    pace0 = np.median(pace0) + shrink * (pace0 - np.median(pace0))
    base = pace0[None, :] + rng.normal(0, sd, (n, C))
    pass_delta = P.get("pass_delta", PASS_DELTA)
    comp = np.array([[c] * n for c in st.compound]).T.astype(object)
    age = np.tile(st.age.to_numpy(float), (n, 1))
    since_stop = np.full((n, C), 99)
    used = [[set(u) for u in st.used] for _ in range(n)]
    wet = st.wet.to_numpy(bool)
    gain = P["gain"]

    def sample_len(c, cur_age, size):
        pool = P["stint_len"].get(c, P["stint_len"]["MEDIUM"])
        pool = pool[pool > cur_age] if (pool > cur_age).sum() >= 5 else np.array([cur_age + 3])
        return rng.choice(pool, size)

    target = np.zeros((n, C))
    for k in range(C):
        target[:, k] = sample_len(st.compound[k], st.age[k], n) if st.compound[k] in DRY else 999
    sc_left = np.zeros(n, int)
    finished = np.zeros((n, C), bool)
    finish_t = np.full((n, C), np.inf)
    laps_done = np.zeros((n, C), int)
    leader_done_t = np.full(n, np.inf)
    for _step in range(laps_left + 3):
        # safety car starts
        new_sc = (sc_left == 0) & (rng.random(n) < P["sc_rate"])
        sc_left[new_sc] = SC_LAPS
        under = sc_left > 0
        # pit decisions
        need_two = np.array([[(not wet[k]) and len(used[i][k]) < 2 for k in range(C)] for i in range(n)])
        remaining = total_laps - lap
        want = (age >= target) | (under[:, None] & (age >= 0.6 * target) & (remaining > 8))
        want |= need_two & (remaining <= 2)
        pit = want & (remaining >= 2) & (since_stop > 3) & ~finished
        pit &= ~((~need_two) & (remaining < 6))
        slope = np.vectorize(lambda c: P["slope"].get(c, 0.03))(comp)
        lt = base + slope * (age - st.age.to_numpy(float)[None, :])
        j = np.clip(since_stop + 1, 2, 12)
        fresh = np.where(since_stop < 99, np.vectorize(lambda v: float(gain.get(v, 0.0)))(j), 0.0)
        lt = lt + fresh + rng.laplace(0, P["noise"], (n, C))
        loss = np.where(under[:, None], P["loss_neutral"], P["loss_green"])
        lt = lt + pit * loss
        lt = np.where(under[:, None], base * 1.35 + pit * P["loss_neutral"], lt)
        new_t = t + lt
        # traffic: process cars in track order, vectorised over runs
        order = np.argsort(t, axis=1)
        prev_new = np.full(n, -np.inf)
        prev_lt = np.full(n, np.inf)
        rows_idx = np.arange(n)
        for pos in range(C):
            k = order[:, pos]
            cand = new_t[rows_idx, k]
            mylt = lt[rows_idx, k]
            blocked = (cand < prev_new + FOLLOW_GAP) & ((prev_lt - mylt) < pass_delta) & ~under & ~pit[rows_idx, k]
            cand = np.where(blocked, prev_new + FOLLOW_GAP, cand)
            if under.any():  # bunch the field behind the safety car
                cand = np.where(under & np.isfinite(prev_new), np.maximum(cand, prev_new + 0.8), cand)
            new_t[rows_idx, k] = cand
            prev_new, prev_lt = cand, mylt
        # update state
        active = ~finished
        t = np.where(active, new_t, t)
        lap = lap + active
        age = np.where(active, age + 1, age)
        since_stop = np.where(active, since_stop + 1, since_stop)
        for i, k in zip(*np.nonzero(pit & active)):
            c = comp[i, k]
            opts, p = P["next"].get(c, (DRY, [1 / 3] * 3))
            if len(used[i][k]) < 2:
                choices = [o for o in opts if o != c] or [x for x in DRY if x != c]
                pp = np.array([p[opts.index(o)] if o in opts else 0.1 for o in choices])
                c2 = rng.choice(choices, p=pp / pp.sum())
            else:
                c2 = rng.choice(opts, p=p)
            comp[i, k] = c2
            used[i][k].add(c2)
            age[i, k] = 0
            since_stop[i, k] = 0
            target[i, k] = sample_len(c2, 0, 1)[0]
        sc_left = np.maximum(sc_left - 1, 0)
        # chequered flag: leader completes total laps; others finish on their next crossing
        lead_now = (lap > total_laps) & ~finished
        first = np.isinf(leader_done_t) & lead_now.any(axis=1)
        leader_done_t[first] = np.where(lead_now[first], t[first], np.inf).min(axis=1)
        done_now = active & ((lap > total_laps) | (t >= leader_done_t[:, None]))
        finish_t = np.where(done_now & ~finished, t, finish_t)
        laps_done = np.where(done_now & ~finished, lap - 1, laps_done)
        finished |= done_now
        if finished.all():
            break
    key = -laps_done * 1e6 + np.where(np.isfinite(finish_t), finish_t, 1e9)
    return np.argsort(np.argsort(key, axis=1), axis=1) + 1


def actual_result(race: pd.DataFrame) -> pd.DataFrame:
    r = race.copy()
    r["end"] = pd.to_datetime(r.date_start, utc=True) + pd.to_timedelta(r.lap_duration, unit="s")
    last = r.sort_values("lap_number").groupby("driver_number").tail(1)
    last = last.assign(key=-last.lap_number * 1e6 + (last.end - last.end.min()).dt.total_seconds())
    last = last.sort_values("key")
    last["final_pos"] = np.arange(1, len(last) + 1)
    total = int(r.lap_number.max())
    last["finished"] = last.lap_number >= total - 3
    return last[["driver_number", "final_pos", "finished"]]


CONFIGS = {"s3": {"pace_mix": 1.0, "pace_sd": 0.3},
           "s3_pass15": {"pace_mix": 1.0, "pace_sd": 0.3, "pass_delta": 1.5},
           "s3_shr5": {"pace_mix": 1.0, "pace_sd": 0.3, "shrink": 0.5},
           "s3_shr5_pass15": {"pace_mix": 1.0, "pace_sd": 0.3, "shrink": 0.5, "pass_delta": 1.5},
           "s3_shr3_pass25": {"pace_mix": 1.0, "pace_sd": 0.2, "shrink": 0.3, "pass_delta": 2.5}}


# chosen on 2024-25 backtest moments only (best mean winner log-prob and order error); checked on 2026
DEFAULT = "s3_shr3_pass25"


def backtest(fracs=(0.25, 0.5, 0.75), n=300, min_races=20):
    from scipy.stats import spearmanr
    raw = S.load_raw()
    races = raw.groupby("session_key").session_date.min().sort_values()
    rows = []
    for idx, (sk, date) in enumerate(races.items()):
        if idx < min_races:
            continue
        race = raw.loc[raw.session_key.eq(sk)]
        if not race.is_dry.astype("boolean").fillna(True).all():
            continue
        P = estimate_params(raw, pd.Timestamp(date, tz="UTC") if pd.Timestamp(date).tzinfo is None else pd.Timestamp(date),
                            race.circuit_short_name.iloc[0], int(race.year.iloc[0]) >= 2026)
        act = actual_result(race)
        total = int(race.lap_number.max())
        start = pd.to_datetime(race.date_start, utc=True)
        for frac in fracs:
            T = start.min() + (start.max() - start.min()) * frac
            st = freeze_state(race, T)
            if st.empty:
                continue
            st["now"] = np.arange(1, len(st) + 1)
            owed = np.array([len(u) < 2 for u in st.used]) & ~st.wet.to_numpy()
            st["adj"] = (st.t + owed * P["loss_green"] - st.lap * 1e4).rank(method="first")
            m0 = st.merge(act, on="driver_number")
            fin = m0.finished.to_numpy()
            if fin.sum() < 8:
                continue
            true = m0.loc[fin, "final_pos"].rank()
            win = act.loc[act.final_pos.idxmin(), "driver_number"]
            res = {"winner_now_pos": int(list(st.driver_number).index(win) + 1) if win in set(st.driver_number) else 99,
                   "session_key": int(sk), "frac": frac, "y2026": int(race.year.iloc[0]) >= 2026, "cars": int(fin.sum())}
            for c in ["now", "adj"]:
                pr = m0.loc[fin, c].rank()
                res[f"rho_{c}"] = float(spearmanr(pr, true).statistic)
                res[f"mae_{c}"] = float((pr - true).abs().mean())
            for name, cfg in CONFIGS.items():
                pos = simulate(st, total, {**P, **cfg}, n=n, seed=int(sk))
                pr = pd.Series(pos.mean(axis=0))[fin].rank()
                res[f"rho_{name}"] = float(spearmanr(pr, true.to_numpy()).statistic)
                res[f"mae_{name}"] = float((pr.to_numpy() - true.to_numpy()).__abs__().mean())
                pw = float((pos[:, list(st.driver_number).index(win)] == 1).mean()) if win in set(st.driver_number) else 0.0
                res[f"logp_{name}"] = float(np.log(max(pw, 1 / n)))
            rows.append(res)
            print(json.dumps({k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in res.items()}), flush=True)
    out = pd.DataFrame(rows)
    out.to_parquet(HERE / "dev_v5" / "racesim_backtest2.parquet", index=False)
    cols = [c for c in out if c.startswith(("rho_", "mae_", "logp_"))]
    for tag, part in (("2024-25 (choose here)", out.loc[~out.y2026]), ("2026 (check)", out.loc[out.y2026])):
        print(tag, len(part))
        print(part.groupby("frac")[cols].mean().round(3).T.to_string())
    return out


if __name__ == "__main__":
    if sys.argv[1] == "backtest":
        backtest()
    else:
        sk, frac = int(sys.argv[1]), float(sys.argv[2])
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
        raw = S.load_raw()
        race = raw.loc[raw.session_key.eq(sk)]
        date = pd.Timestamp(race.session_date.iloc[0])
        date = date if date.tzinfo else date.tz_localize("UTC")
        P = {**estimate_params(raw, date, race.circuit_short_name.iloc[0], int(race.year.iloc[0]) >= 2026),
             **CONFIGS[DEFAULT]}
        start = pd.to_datetime(race.date_start, utc=True)
        T = start.min() + (start.max() - start.min()) * frac
        st = freeze_state(race, T)
        pos = simulate(st, int(race.lap_number.max()), P, n=n)
        st["expected_pos"] = pos.mean(axis=0)
        st["p_win"] = (pos == 1).mean(axis=0)
        st["p_podium"] = (pos <= 3).mean(axis=0)
        st["p_points"] = (pos <= 10).mean(axis=0)
        st["now"] = np.arange(1, len(st) + 1)
        act = actual_result(race)
        out = st.merge(act, on="driver_number", how="left")
        print(out[["driver_number", "now", "lap", "compound", "age", "expected_pos", "p_win", "p_podium", "p_points",
                   "final_pos"]].sort_values("expected_pos").round(2).to_string(index=False))
