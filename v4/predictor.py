"""Usable V4 pace predictor: train on archived races, predict the next lap for every car.

Input contract (same normalized schema as artifacts/datasets/*/laps.parquet):
  * completed laps of the current race so far (with lap_duration, available_at, flags);
  * one "current" row per car to forecast: lap_number, date_start (the lap's start time),
    compound, tyre_age, stint_number, stint_start_lap, weather, interval, gap_to_leader,
    and lap_duration left missing.
Output: point forecast plus 80%/90% ranges for each current row that has at least three
earlier clean laps.

Example:
    p = V4Predictor.train([orig_laps, laps_2026], recipe, "v4/models/v4-final")
    p = V4Predictor.load("v4/models/v4-final")
    out = p.predict(race_so_far_plus_current_rows)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intervals as I  # noqa: E402
import v4b  # noqa: E402
import v4lib as L  # noqa: E402
from pitwall_bench.forecast import build_features  # noqa: E402


def features_from_raw(raw: pd.DataFrame, race_control: dict | None = None) -> pd.DataFrame:
    """All V4-V9 features for every lap-start row (no caching).

    race_control: {session_key: [OpenF1 race_control messages]} for V9 features; by default the
    archived raw files are used. Messages timed after a lap's start are ignored for that lap.
    """
    import v5
    import v6
    import v8
    import v9
    feat = build_features(raw).reset_index(drop=True)
    feat = pd.concat([feat, L._field_features(feat), L._extra_features(raw, feat)], axis=1)
    feat = pd.concat([feat, v4b._ahead(raw, feat), v5._trend(raw, feat), v6._telemetry(raw, feat),
                      v8._fresh(raw, feat), v9._rc(feat, race_control)], axis=1)
    for c in (L.V4_NUMERIC + v4b.AHEAD_FEATURES + v5.TREND_FEATURES + v6.TELEMETRY_FEATURES + v8.V8_FEATURES
              + v9.RC_FEATURES):
        feat[c] = pd.to_numeric(feat[c], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    feat["session_date"] = pd.to_datetime(feat.session_date, utc=True)
    feat["season"] = pd.to_numeric(feat.year, errors="coerce")
    feat["is_2026_regs"] = (feat.season >= 2026).astype(float)
    return feat


class V4Predictor:
    def __init__(self, models, recipe: dict, calibration: dict):
        self.models, self.recipe, self.calibration = models, recipe, calibration

    @classmethod
    def train(cls, raw_frames: list[pd.DataFrame], recipe: dict, out_dir: str | Path,
              calibration_predictions: pd.DataFrame | None = None, calibration_features: pd.DataFrame | None = None):
        from catboost import CatBoostRegressor
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        feats = [features_from_raw(r) for r in raw_frames]
        train = pd.concat([f.loc[f.target_eligible] for f in feats], ignore_index=True)
        cfg = recipe["config"]
        numeric, cats = L.feature_lists(cfg)
        cols = numeric + cats
        y = train.target_lap_time.to_numpy(float) - L.base_values(train, cfg)
        files = []
        for seed in recipe["seeds"]:
            m = CatBoostRegressor(iterations=cfg.get("iterations", 500), depth=cfg.get("depth", 6),
                                  learning_rate=cfg.get("learning_rate", .035), loss_function=cfg.get("loss", "MAE"),
                                  l2_leaf_reg=cfg.get("l2", 10.), random_seed=seed, task_type=cfg.get("device", "GPU"),
                                  devices="0", border_count=128, max_ctr_complexity=1, verbose=False,
                                  allow_writing_files=False)
            m.fit(train[cols], y, cat_features=cats)
            path = out / f"model_seed{seed}.cbm"
            m.save_model(str(path))
            files.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        hgb_meta = None
        if float(cfg.get("hgb_weight", 0)) > 0:
            import joblib
            hgb, hnum, hcats = L.hgb_fit(train, cfg, recipe["seeds"][0])
            joblib.dump(hgb, out / "hgb_model.joblib")
            hgb_meta = {"file": "hgb_model.joblib", "weight": float(cfg["hgb_weight"]), "numeric": hnum,
                        "categories": hcats,
                        "sha256": hashlib.sha256((out / "hgb_model.joblib").read_bytes()).hexdigest()}
        mlp_meta = None
        if float(cfg.get("mlp_weight", 0)) > 0:
            import joblib
            mfiles = []
            for seed in recipe["seeds"]:
                path = out / f"mlp_seed{seed}.joblib"
                joblib.dump(L.MLPModel(cfg).fit(train, seed), path)
                mfiles.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            mlp_meta = {"files": mfiles, "weight": float(cfg["mlp_weight"])}
        calibration = {}
        if calibration_predictions is not None:
            df = calibration_predictions.merge(calibration_features[["row_id", "prior_clean_std_5", "interval"]],
                                               on="row_id", validate="one_to_one")
            score = I.difficulty(df)
            resid = (df.target_lap_time - df.prediction).to_numpy()
            edges = np.quantile(score, [.25, .5, .75])
            b = np.searchsorted(edges, score)
            calibration = {"edges": edges.tolist(), "quantiles": {
                lvl: {"lo": [float(np.quantile(resid[b == k], lo)) for k in range(4)],
                      "hi": [float(np.quantile(resid[b == k], hi)) for k in range(4)]}
                for lvl, (lo, hi) in I.LEVELS.items()}, "n": int(len(resid))}
        meta = {"recipe": recipe, "columns": cols, "categorical": cats, "models": files, "hgb": hgb_meta,
                "mlp": mlp_meta,
                "training_rows": int(len(train)), "training_races": int(train.session_key.nunique()),
                "calibration": calibration}
        (out / "predictor.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return cls.load(out)

    @classmethod
    def load(cls, model_dir: str | Path) -> "V4Predictor":
        from catboost import CatBoostRegressor
        d = Path(model_dir)
        meta = json.loads((d / "predictor.json").read_text(encoding="utf-8"))
        models = []
        for item in meta["models"]:
            path = d / item["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Model file checksum mismatch: {path.name}")
            m = CatBoostRegressor()
            m.load_model(str(path))
            models.append(m)
        obj = cls(models, meta["recipe"], meta["calibration"])
        obj.columns, obj.categorical = meta["columns"], meta["categorical"]
        obj.hgb, obj.hgb_meta = None, meta.get("hgb")
        if obj.hgb_meta:
            import joblib
            path = d / obj.hgb_meta["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != obj.hgb_meta["sha256"]:
                raise ValueError("HGB model checksum mismatch")
            obj.hgb = joblib.load(path)
        obj.mlps, obj.mlp_meta = [], meta.get("mlp")
        if obj.mlp_meta:
            import joblib
            for item in obj.mlp_meta["files"]:
                path = d / item["file"]
                if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                    raise ValueError("MLP model checksum mismatch")
                obj.mlps.append(joblib.load(path))
        return obj

    def predict_features(self, feat: pd.DataFrame) -> np.ndarray:
        cfg = self.recipe["config"]
        base = L.base_values(feat, cfg)
        cat = base + np.mean([m.predict(feat[self.columns]) for m in self.models], axis=0)
        wh = self.hgb_meta["weight"] if self.hgb is not None else 0.0
        wm = self.mlp_meta["weight"] if self.mlps else 0.0
        pred = (1 - wh - wm) * cat
        if wh:
            h = self.hgb_meta
            pred += wh * (base + self.hgb.predict(L.hgb_frame(feat, h["numeric"], h["categories"])))
        if wm:
            pred += wm * np.mean([m.predict(feat) for m in self.mlps], axis=0)
        return pred

    def predict_stint(self, race_laps: pd.DataFrame, horizon_model_dir: str | Path, laps_ahead: int = 10,
                      race_control: dict | None = None) -> pd.DataFrame:
        """Forecast the next `laps_ahead` laps on the current tyres for every current row.

        Uses the separately trained direct multi-lap model (see `train_horizon`). Weather and
        traffic are held at their lap-start values; no pit stop, incident or rain is modelled.
        """
        from catboost import CatBoostRegressor
        d = Path(horizon_model_dir)
        meta = json.loads((d / "horizon.json").read_text(encoding="utf-8"))
        model = CatBoostRegressor()
        model.load_model(str(d / meta["model"]))
        current = race_laps.lap_duration.isna()
        feat = features_from_raw(race_laps, race_control)
        ids = set((race_laps.loc[current, "session_key"].astype(str) + ":" + race_laps.loc[current, "driver_number"]
                   .astype(str) + ":" + race_laps.loc[current, "lap_number"].astype(str)))
        feat = feat.loc[feat.row_id.isin(ids)]
        rows = []
        for h in range(1, laps_ahead + 1):
            f = feat.copy()
            f["h"] = h
            f["tyre_age_at_target"] = f.tyre_age + h - 1
            f["lap_at_target"] = pd.to_numeric(f.lap_number) + h - 1
            f["stint_lap_at_target"] = f.stint_lap + h - 1
            f["prediction"] = L.base_values(f, meta["config"]) + model.predict(f[meta["columns"]])
            rows.append(f[["row_id", "driver_number", "lap_number", "h", "lap_at_target", "tyre_age_at_target",
                           "prediction"]])
        return pd.concat(rows, ignore_index=True).sort_values(["driver_number", "h"]).reset_index(drop=True)

    @staticmethod
    def train_horizon(raw_frames: list[pd.DataFrame], cfg: dict, out_dir: str | Path, seed: int = 17) -> Path:
        from catboost import CatBoostRegressor
        import horizon as Hz
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        rows = pd.concat([Hz.horizon_rows(features_from_raw(r), r) for r in raw_frames], ignore_index=True)
        numeric, cats = L.feature_lists(cfg)
        cols = numeric + Hz.HORIZON_EXTRA + cats
        m = CatBoostRegressor(iterations=cfg.get("iterations", 600), depth=6, learning_rate=cfg.get("learning_rate", .05),
                              loss_function="MAE", l2_leaf_reg=cfg.get("l2", 10.), random_seed=seed, task_type="GPU", devices="0",
                              border_count=128, max_ctr_complexity=1, verbose=False, allow_writing_files=False)
        m.fit(rows[cols], rows.target_h.to_numpy(float) - L.base_values(rows, cfg), cat_features=cats)
        m.save_model(str(out / "horizon_model.cbm"))
        meta = {"config": cfg, "columns": cols, "model": "horizon_model.cbm", "rows": int(len(rows)),
                "sha256": hashlib.sha256((out / "horizon_model.cbm").read_bytes()).hexdigest(),
                "contract": "direct h=1..10 same-stint clean-lap forecasts; weather/traffic held at origin"}
        (out / "horizon.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out

    LIVE_WINDOW, LIVE_MIN, LIVE_WEIGHT = 100, 30, 0.7  # chosen on 2024-26 development races

    def predict(self, race_laps: pd.DataFrame, race_control: dict | None = None,
                cutoff_tol: float | None = None) -> pd.DataFrame:
        """Next-lap forecasts and ranges for rows whose lap_duration is missing.

        Ranges blend historical binned conformal quantiles with the quantiles of this race's
        own residuals on clean laps already published before each car's lap start (live blend).
        race_control: {session_key: messages so far} (V9 models); default = archived raw files.
        cutoff_tol: seconds after lap start up to which lap-feed data counts as published (Task B,
        taskb.py). None (default) = the timing the model was trained for (recipe "timing", e.g. 1.0 s
        for models/v11_live; 0 for V4-V9E3 models, the original lap-start cutoff). 1.0 makes sure the
        lap that just finished is used (otherwise dropped in ~50% of rows by 1 ms archive rounding).
        """
        if cutoff_tol is None:
            cutoff_tol = float(self.recipe.get("timing", {}).get("tol_seconds", 0.0))
        if cutoff_tol:
            race_laps = race_laps.copy()
            shift = pd.to_timedelta(float(cutoff_tol), unit="s")
            for c in ["available_at", "lap_end_time"]:
                if c in race_laps:
                    race_laps[c] = pd.to_datetime(race_laps[c], utc=True, errors="coerce") - shift
        current = race_laps.lap_duration.isna()
        if not current.any():
            raise ValueError("Mark the laps to forecast with a missing lap_duration")
        all_feat = features_from_raw(race_laps, race_control)
        ids = set((race_laps.loc[current, "session_key"].astype(str) + ":" + race_laps.loc[current, "driver_number"]
                   .astype(str) + ":" + race_laps.loc[current, "lap_number"].astype(str)))
        feat = all_feat.loc[all_feat.row_id.isin(ids)].copy()
        out = feat[["row_id", "session_key", "driver_number", "lap_number", "compound", "tyre_age"]].copy()
        out["lap_number"] = out.lap_number.astype(int)
        out["prediction"] = self.predict_features(feat)
        cal = self.calibration
        if not cal:
            return out.reset_index(drop=True)
        done = all_feat.loc[all_feat.target_eligible].copy()
        done["resid"] = done.target_lap_time.to_numpy(float) - self.predict_features(done) if len(done) else []
        avail = L._secs(done.label_available_at) if len(done) else np.array([])
        order = np.argsort(avail, kind="stable")
        avail, resid = avail[order], done.resid.to_numpy()[order] if len(done) else np.array([])
        starts = L._secs(feat.prediction_time)
        b = np.searchsorted(np.asarray(cal["edges"]), I.difficulty(feat))
        for lvl, (qlo, qhi) in I.LEVELS.items():
            lo = np.asarray(cal["quantiles"][lvl]["lo"])[b]
            hi = np.asarray(cal["quantiles"][lvl]["hi"])[b]
            for k, t in enumerate(starts):
                n = np.searchsorted(avail, t, side="right")
                live = resid[max(0, n - self.LIVE_WINDOW):n]
                if len(live) >= self.LIVE_MIN:
                    w = 1 - self.LIVE_WEIGHT
                    lo[k] = w * lo[k] + self.LIVE_WEIGHT * min(np.quantile(live, qlo), lo[k])
                    hi[k] = w * hi[k] + self.LIVE_WEIGHT * max(np.quantile(live, qhi), hi[k])
            out[f"lower{lvl}"] = out.prediction.to_numpy() + lo
            out[f"upper{lvl}"] = out.prediction.to_numpy() + hi
        return out.reset_index(drop=True)
