"""V4 causal features and walk-forward training for conditional clean-lap pace.

Builds on the frozen V3 `forecast.build_features` (unchanged) and adds:
  * field features: what other drivers' recently *published* clean laps did relative to
    their own median-of-five, at the target lap's start (track evolution, wind, common fuel
    burn effects);
  * stint/tyre history: laps into stint, tyre age when the stint started (used sets);
  * traffic dynamics: change in interval since the previous lap start;
  * extra lap-start weather already in the archive (humidity, wind, track-temp drift).
Every added value is known at the target lap's date_start under the V3 archive contract.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pitwall_bench.forecast import FEATURE_CATEGORICAL, FEATURE_NUMERIC, build_features  # noqa: E402

ORIGINAL = ROOT / "artifacts/datasets/quality-v3/laps.parquet"
EXTERNAL = ROOT / "artifacts/datasets/season-2026-external-v3/laps.parquet"
CACHE = Path(__file__).resolve().parent / "cache"

FIELD_FEATURES = ["field_resid_w1", "field_n_w1", "field_resid_w3", "field_n_w3",
                  "field_resid_samecomp_w3", "field_rel_pace_w3"]
EXTRA_FEATURES = ["stint_lap", "tyre_age_at_stint_start", "interval_delta", "humidity",
                  "wind_speed", "track_temp_delta", "resid_last_vs_med5", "resid_med3_vs_med5"]
V4_NUMERIC = FEATURE_NUMERIC + FIELD_FEATURES + EXTRA_FEATURES


def _secs(values) -> np.ndarray:
    """Epoch seconds, independent of the datetime unit (pandas 3 mixes us/ns columns)."""
    return (pd.to_datetime(values, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()


def _field_features(feat: pd.DataFrame) -> pd.DataFrame:
    """For each row, summarise other drivers' clean laps published before its start."""
    out = {name: np.full(len(feat), np.nan) for name in FIELD_FEATURES}
    feat = feat.reset_index(drop=True)
    for _, idx in feat.groupby("session_key").indices.items():
        sess = feat.iloc[idx]
        obs = sess.loc[sess.target_eligible]
        avail = _secs(obs.label_available_at)
        order = np.argsort(avail, kind="stable")
        avail = avail[order]
        resid = (obs.target_lap_time.to_numpy(float) - obs.prior_clean_median_5.to_numpy(float))[order]
        drv = obs.driver_number.to_numpy()[order]
        comp = obs.compound.to_numpy()[order]
        med5 = obs.prior_clean_median_5.to_numpy(float)[order]
        cut = _secs(sess.prediction_time)
        my_drv, my_comp, my_med5 = sess.driver_number.to_numpy(), sess.compound.to_numpy(), sess.prior_clean_median_5.to_numpy(float)
        hi = np.searchsorted(avail, cut, side="right")  # available at or before cutoff
        for k, row in enumerate(idx):
            # one-lap window: ~the latest lap of each other car; three-lap window: smoother
            typical = my_med5[k] if np.isfinite(my_med5[k]) else 90.0
            for tag, width in (("w1", 1.05 * typical), ("w3", 3.05 * typical)):
                lo = np.searchsorted(avail, cut[k] - width, side="left")
                sl = slice(lo, hi[k])
                other = drv[sl] != my_drv[k]
                r = resid[sl][other]
                out[f"field_n_{tag}"][row] = len(r)
                if len(r):
                    out[f"field_resid_{tag}"][row] = np.median(r)
                if tag == "w3" and len(r):
                    same = comp[sl][other] == my_comp[k]
                    if same.sum():
                        out["field_resid_samecomp_w3"][row] = np.median(r[same])
                    out["field_rel_pace_w3"][row] = my_med5[k] - np.median(med5[sl][other])
    return pd.DataFrame(out)


def _extra_features(raw: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    data["date_start"] = pd.to_datetime(data["date_start"], utc=True, errors="coerce")
    data = data.sort_values(["session_key", "driver_number", "date_start", "lap_number"], kind="stable")
    data["prev_interval"] = data.groupby(["session_key", "driver_number"]).interval.shift(1)
    first_temp = data.groupby("session_key").track_temperature.transform("first")
    data["track_temp_delta"] = data.track_temperature - first_temp
    data["stint_lap"] = data.lap_number - data.stint_start_lap
    data["tyre_age_at_stint_start"] = data.tyre_age - data.stint_lap
    data["interval_delta"] = data.interval - data.prev_interval
    data["row_id"] = (data.session_key.astype(str) + ":" + data.driver_number.astype(str) + ":"
                      + data.lap_number.astype(str))
    cols = ["row_id", "stint_lap", "tyre_age_at_stint_start", "interval_delta", "humidity",
            "wind_speed", "track_temp_delta"]
    merged = feat[["row_id"]].merge(data[cols], on="row_id", how="left", validate="one_to_one")
    merged["resid_last_vs_med5"] = (feat.prior_clean_last - feat.prior_clean_median_5).to_numpy()
    merged["resid_med3_vs_med5"] = (feat.prior_clean_median_3 - feat.prior_clean_median_5).to_numpy()
    return merged.drop(columns="row_id")


def build_v4(path: Path, name: str) -> pd.DataFrame:
    CACHE.mkdir(exist_ok=True)
    cache = CACHE / f"{name}_v4_features.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    t = time.perf_counter()
    raw = pd.read_parquet(path)
    feat = build_features(raw).reset_index(drop=True)
    feat = pd.concat([feat, _field_features(feat), _extra_features(raw, feat)], axis=1)
    for c in V4_NUMERIC:
        feat[c] = pd.to_numeric(feat[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    feat["session_date"] = pd.to_datetime(feat.session_date, utc=True)
    feat.to_parquet(cache, index=False)
    print(f"built {name}: {len(feat)} rows, {int(feat.target_eligible.sum())} eligible, "
          f"{time.perf_counter() - t:.1f}s", flush=True)
    return feat


def race_order(feat: pd.DataFrame) -> list[int]:
    return list(feat.groupby("session_key").session_date.min().sort_values(kind="stable").index)


def metrics(y, p) -> dict:
    e = np.abs(np.asarray(y, float) - np.asarray(p, float))
    return {"n": int(len(e)), "mae": float(e.mean()), "median_ae": float(np.median(e)),
            "p90_ae": float(np.quantile(e, .9)), "rmse": float(np.sqrt(np.mean(e ** 2)))}


REFERENCES = {
    "last_clean": lambda f: f.prior_clean_last.to_numpy(float),
    "median3": lambda f: f.prior_clean_median_3.to_numpy(float),
    "median5": lambda f: f.prior_clean_median_5.to_numpy(float),
    "mean10": lambda f: f.prior_clean_mean_10.to_numpy(float),
    "damped_drift": lambda f: f.prior_clean_median_5.to_numpy(float) + 0.5 * np.clip(
        f.prior_stint_slope.to_numpy(float), -.25, .25) * (f.laps_since_clean.to_numpy(float) + (
            np.minimum(f.clean_history_count.to_numpy(float), 5) - 1) / 2),
}


def feature_lists(cfg: dict) -> tuple[list[str], list[str]]:
    numeric = list(V4_NUMERIC if cfg.get("v4_features", True) else FEATURE_NUMERIC)
    if not cfg.get("field", True):
        numeric = [c for c in numeric if c not in FIELD_FEATURES]
    numeric += [c for c in cfg.get("extra_numeric", []) if c not in numeric]
    cats = [c for c in FEATURE_CATEGORICAL if cfg.get("driver_id", False) or c != "driver_number"]
    return numeric, cats


def base_values(frame: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Anchor the trees correct. Default = median of last five clean laps (V3/V4)."""
    kind = cfg.get("base", "median5")
    med5 = frame.prior_clean_median_5.to_numpy(float)
    if kind == "median5":
        return med5
    if kind == "last":
        return frame.prior_clean_last.to_numpy(float)
    if kind.startswith("median5+field"):  # e.g. "median5+field:0.5" -> shift by half the field trend
        weight = float(kind.split(":")[1]) if ":" in kind else 1.0
        return med5 + weight * np.nan_to_num(frame.field_resid_w1.to_numpy(float), nan=0.0)
    raise ValueError(kind)


HGB_DEFAULT = {"learning_rate": .05, "max_iter": 600, "max_leaf_nodes": 48, "min_samples_leaf": 40,
               "l2_regularization": 1.0}


def hgb_frame(frame: pd.DataFrame, numeric: list[str], categories: dict) -> pd.DataFrame:
    x = frame[numeric].astype(float)
    for c, cats in categories.items():
        x[c] = pd.Categorical(frame[c].astype(str), categories=cats)
    return x


def hgb_fit(train: pd.DataFrame, cfg: dict, seed: int):
    """sklearn HistGradientBoosting (absolute error) on the same features and anchor."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    numeric, cats = feature_lists(cfg)
    # sklearn's binning crashes on an all-missing column; such a column carries no information, so it
    # is left out (the returned list is what predict uses). Never triggers on the real 2023-26 data.
    numeric = [c for c in numeric if train[c].notna().any()]
    categories = {c: sorted(train[c].astype(str).unique()) for c in cats}
    model = HistGradientBoostingRegressor(loss="absolute_error", categorical_features="from_dtype",
                                          random_state=seed, **{**HGB_DEFAULT, **cfg.get("hgb", {})})
    model.fit(hgb_frame(train, numeric, categories), train.target_lap_time.to_numpy(float) - base_values(train, cfg))
    return model, numeric, categories


class MLPModel:
    """Small MLP on standardized numeric features + missing flags + one-hot categories (L1 loss)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.numeric, self.cats = feature_lists(cfg)
        # V9: race-control features help the trees but not the MLP; recipes may drop them here
        drop = set(cfg.get("mlp_drop", []))
        self.numeric = [c for c in self.numeric if c not in drop]

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        s = self.stats
        x = frame[self.numeric].astype(float).clip(s["q1"], s["q99"], axis=1)
        miss = x.isna().astype(np.float32).to_numpy()
        x = ((x.fillna(s["med"]) - s["mu"]) / s["sd"]).to_numpy(np.float32)
        parts = [x, miss]
        for c in self.cats:
            levels = s["levels"][c]
            idx = {v: i for i, v in enumerate(levels)}
            oh = np.zeros((len(frame), len(levels)), np.float32)
            codes = frame[c].astype(str).map(idx)
            ok = codes.notna().to_numpy()
            oh[np.where(ok)[0], codes[ok].astype(int).to_numpy()] = 1
            parts.append(oh)
        return np.hstack(parts)

    def _net(self, width: int):
        import torch
        return torch.nn.Sequential(torch.nn.Linear(width, 256), torch.nn.GELU(), torch.nn.Dropout(.1),
                                   torch.nn.Linear(256, 128), torch.nn.GELU(), torch.nn.Linear(128, 1))

    def fit(self, train: pd.DataFrame, seed: int = 17, epochs: int = 25):
        import torch
        num = train[self.numeric].astype(float)
        q1, q99 = num.quantile(.01), num.quantile(.99)
        clipped = num.clip(q1, q99, axis=1)
        med = clipped.median()
        filled = clipped.fillna(med)
        self.stats = {"q1": q1, "q99": q99, "med": med, "mu": filled.mean(), "sd": filled.std().replace(0, 1),
                      "levels": {c: sorted(train[c].astype(str).unique()) for c in self.cats}}
        x = self._design(train)
        y = (train.target_lap_time.to_numpy(float) - base_values(train, self.cfg)).astype(np.float32)
        clip = np.quantile(np.abs(y), .995)
        y = np.clip(y, -clip, clip)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        self.net = self._net(x.shape[1]).to(dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=1e-4)
        steps = epochs * int(np.ceil(len(x) / 512))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
        X, Y = torch.tensor(x, device=dev), torch.tensor(y, device=dev)
        self.net.train()
        for _ in range(epochs):
            perm = torch.randperm(len(X), device=dev)
            for i in range(0, len(X), 512):
                b = perm[i:i + 512]
                loss = torch.nn.functional.l1_loss(self.net(X[b]).squeeze(1), Y[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        self.net.eval().cpu()
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        import torch
        with torch.no_grad():
            out = self.net(torch.tensor(self._design(frame))).squeeze(1).numpy()
        return base_values(frame, self.cfg) + out


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, cfg: dict, seed: int) -> np.ndarray:
    """CatBoost, optionally blended with sklearn HGB (hgb_weight) and an MLP (mlp_weight)."""
    wh, wm = float(cfg.get("hgb_weight", 0.0)), float(cfg.get("mlp_weight", 0.0))
    pred = (1 - wh - wm) * _catboost_fit_predict(train, test, cfg, seed)
    if wh > 0:
        model, numeric, categories = hgb_fit(train, cfg, seed)
        pred += wh * (base_values(test, cfg) + model.predict(hgb_frame(test, numeric, categories)))
    if wm > 0:
        pred += wm * MLPModel(cfg).fit(train, seed).predict(test)
    return pred


def _catboost_fit_predict(train: pd.DataFrame, test: pd.DataFrame, cfg: dict, seed: int) -> np.ndarray:
    from catboost import CatBoostRegressor
    numeric, cats = feature_lists(cfg)
    cols = numeric + cats
    weights = None
    if cfg.get("half_life_days"):
        age = (test.session_date.min() - train.session_date).dt.total_seconds().to_numpy() / 86400
        weights = 0.5 ** (age / cfg["half_life_days"])
    device = cfg.get("device", "GPU")
    model = CatBoostRegressor(
        iterations=cfg.get("iterations", 500), depth=cfg.get("depth", 6),
        learning_rate=cfg.get("learning_rate", .035), loss_function=cfg.get("loss", "MAE"),
        l2_leaf_reg=cfg.get("l2", 10.), random_seed=seed, task_type=device,
        border_count=128, max_ctr_complexity=1, verbose=False,
        allow_writing_files=False, **({"devices": "0"} if device == "GPU" else {"thread_count": 6}))
    base_tr, base_te = base_values(train, cfg), base_values(test, cfg)
    if cfg.get("ratio"):  # relative target in PERCENT: 100 * (lap / anchor - 1)
        # (MAE leaf steps do not scale with the target; a unit-scale ratio overshoots badly)
        scale = float(cfg.get("ratio_scale", 1.0))
        model.fit(train[cols], scale * (train.target_lap_time.to_numpy(float) / base_tr - 1), cat_features=cats,
                  sample_weight=weights)
        return base_te * (1 + model.predict(test[cols]) / scale)
    model.fit(train[cols], train.target_lap_time.to_numpy(float) - base_tr, cat_features=cats, sample_weight=weights)
    return base_te + model.predict(test[cols])


def walk_forward(history: pd.DataFrame, targets_by_race: list[tuple[int, pd.DataFrame]],
                 cfg: dict, seeds=(17,), refit_every: int = 1) -> pd.DataFrame:
    """Predict each race from all eligible rows of races that started before it.

    `history` holds eligible rows of every race that may serve as training data;
    a race's own rows enter training only for later races.
    """
    preds, train_cutoff_model = [], None
    for i, (race, frame) in enumerate(targets_by_race):
        start = frame.session_date.min()
        if i % refit_every == 0:
            train = history.loc[history.session_date < start]
            block = pd.concat([f for _, f in targets_by_race[i:i + refit_every]])
            p = np.mean([fit_predict(train, block, cfg, s) for s in seeds], axis=0)
            block_pred = pd.Series(p, index=block.row_id.to_numpy())
        out = frame[["row_id", "session_key", "target_lap_time"]].copy()
        out["prediction"] = block_pred.loc[frame.row_id.to_numpy()].to_numpy()
        preds.append(out)
    return pd.concat(preds, ignore_index=True)


def race_bootstrap(df: pd.DataFrame, a: str, b: str, n: int = 10000, seed: int = 0) -> list[float]:
    """Paired whole-race bootstrap 95% interval of MAE(a) - MAE(b)."""
    g = df.assign(ea=(df.target_lap_time - df[a]).abs(), eb=(df.target_lap_time - df[b]).abs()) \
          .groupby("session_key").agg(sa=("ea", "sum"), sb=("eb", "sum"), n=("ea", "size"))
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(g), size=(n, len(g)))
    sa, sb, cnt = (g[c].to_numpy()[pick].sum(1) for c in ["sa", "sb", "n"])
    diff = (sa - sb) / cnt
    return [float(np.quantile(diff, .025)), float(np.quantile(diff, .975))]
