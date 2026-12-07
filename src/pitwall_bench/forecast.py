"""Causal lap-start pace forecasting with chronological, whole-session evaluation.

Estimand: duration of a numbered, completed, dry, green, non-pit lap, conditional
on those target quality restrictions. This does not predict incidents or race
finishing positions. All inputs are observable at the target lap's start.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

FEATURE_NUMERIC = [
    "lap_number", "tyre_age", "prior_lap_time", "prior_clean_last", "prior_clean_median_3",
    "prior_clean_median_5", "prior_clean_mean_10", "prior_clean_std_5",
    "prior_stint_slope", "clean_history_count", "laps_since_clean",
    "compound_changed", "track_temperature", "air_temperature", "rainfall",
    "interval", "gap_to_leader",
]
FEATURE_CATEGORICAL = ["driver_number", "circuit_short_name", "compound"]
FEATURES = FEATURE_NUMERIC + FEATURE_CATEGORICAL
FORBIDDEN_FEATURES = {
    "lap_duration", "target_lap_time", "lap_end_time", "lap_end", "is_pit_in_lap",
    "is_pit_out_lap", "is_neutralized", "duration_sector_1", "duration_sector_2",
    "duration_sector_3", "position_final", "session_result",
}


def _bool(value: Any) -> bool:
    if value is None or pd.isna(value):
        return False
    if isinstance(value, str):
        return value.lower() in {"true", "1", "yes"}
    return bool(value)


def _clean(row: dict[str, Any]) -> bool:
    duration = row.get("lap_duration", np.nan)
    compound = str(row.get("compound", "")).upper()
    return (
        pd.notna(duration) and 40.0 < float(duration) < 180.0
        and compound in {"SOFT", "MEDIUM", "HARD"}
        and ("is_clean_target" not in row or _bool(row.get("is_clean_target")))
        and not any(_bool(row.get(k)) for k in ["is_pit_in_lap", "is_pit_out_lap", "is_neutralized"])
        and not _bool(row.get("rainfall"))
    )


def build_features(laps: pd.DataFrame) -> pd.DataFrame:
    """Produce lap-start rows, with targets separate from the feature allowlist.

    Histories contain only earlier *completed* laps. Future target quality flags
    never decide which past observations exist. The current target's flags only
    set target_eligible. There is no full-session normalization or realized
    race-distance feature. Input weather/gaps must already be backward-asof.
    """
    required = {"session_key", "driver_number", "lap_number", "lap_duration", "date_start", "compound", "tyre_age"}
    missing = required - set(laps.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    data = laps.copy()
    data["date_start"] = pd.to_datetime(data["date_start"], utc=True, errors="coerce")
    data["lap_duration"] = pd.to_numeric(data["lap_duration"], errors="coerce")
    data["lap_number"] = pd.to_numeric(data["lap_number"], errors="coerce")
    computed_end = data["date_start"] + pd.to_timedelta(data["lap_duration"], unit="s")
    if "lap_end_time" in data:
        data["lap_end_time"] = pd.to_datetime(data["lap_end_time"], utc=True, errors="coerce").fillna(computed_end)
    else:
        data["lap_end_time"] = computed_end
    if "available_at" in data:
        data["_label_available_at"] = pd.to_datetime(data["available_at"], utc=True, errors="coerce").fillna(data["lap_end_time"])
        if (data["_label_available_at"] < data["lap_end_time"]).any():
            raise ValueError("Lap duration cannot be published before completion")
    else:
        data["_label_available_at"] = data["lap_end_time"]
    for observed in ["weather_observed_at", "interval_observed_at", "weather_available_at", "interval_available_at"]:
        if observed in data:
            timestamps = pd.to_datetime(data[observed], utc=True, errors="coerce")
            if (timestamps > data["date_start"]).any():
                raise ValueError(f"Input has future observations in {observed}")
    if "circuit_short_name" not in data:
        data["circuit_short_name"] = data.get("country_name", "unknown")
    if "session_date" not in data:
        data["session_date"] = data.groupby("session_key")["date_start"].transform("min")
    data["session_date"] = pd.to_datetime(data["session_date"], utc=True, errors="coerce")
    ids = ["session_key", "driver_number", "lap_number"]
    if data.duplicated(ids).any():
        raise ValueError("Duplicate session/driver/lap identity; resolve source records before forecasting")
    records: list[dict[str, Any]] = []
    for _, group in data.groupby(["session_key", "driver_number"], sort=False):
        rows = group.sort_values(["date_start", "lap_number"], kind="stable").to_dict("records")
        for i, current in enumerate(rows):
            cutoff = current["date_start"]
            if pd.isna(cutoff):
                continue
            history = [r for r in rows[:i] if pd.notna(r["_label_available_at"])
                       and r["_label_available_at"] <= cutoff and r["lap_number"] < current["lap_number"]]
            clean = [r for r in history if _clean(r)]
            if len(clean) < 3:
                continue
            previous = history[-1]
            values = np.asarray([float(r["lap_duration"]) for r in clean], dtype=float)
            same_stint = [r for r in clean if r.get("stint_number", -1) == current.get("stint_number", -2)][-6:]
            slope = 0.0
            if len(same_stint) >= 3:
                ages = np.asarray([r["tyre_age"] for r in same_stint], dtype=float)
                times = np.asarray([r["lap_duration"] for r in same_stint], dtype=float)
                if np.isfinite(ages).all() and np.ptp(ages) > 0:
                    slope = float(np.polyfit(ages, times, 1)[0])
            record = {k: current.get(k) for k in ["session_key", "year", "session_date", "country_name", "driver_number", "circuit_short_name", "lap_number", "compound", "tyre_age"]}
            record.update({
                "row_id": ":".join(str(current[k]) for k in ids),
                "prediction_time": cutoff,
                "available_at": cutoff,  # prediction feature cutoff, NOT raw label availability
                "label_available_at": current["_label_available_at"],
                "target_lap_time": current["lap_duration"],
                "target_eligible": _clean(current),
                "prior_lap_time": previous["lap_duration"],
                "prior_clean_last": float(values[-1]),
                "prior_clean_median_3": float(np.median(values[-3:])),
                "prior_clean_median_5": float(np.median(values[-5:])),
                "prior_clean_mean_10": float(np.mean(values[-10:])),
                "prior_clean_std_5": float(np.std(values[-5:])),
                "prior_stint_slope": slope,
                "clean_history_count": min(len(clean), 100),
                "laps_since_clean": float(current["lap_number"] - clean[-1]["lap_number"]),
                "compound_changed": float(current["compound"] != previous.get("compound")),
            })
            for name in ["track_temperature", "air_temperature", "rainfall", "interval", "gap_to_leader"]:
                record[name] = pd.to_numeric(current.get(name, np.nan), errors="coerce")
            records.append(record)
    if not records:
        raise ValueError("No rows with at least three clean completed historical laps")
    result = pd.DataFrame(records).sort_values(["session_date", "session_key", "driver_number", "lap_number"]).reset_index(drop=True)
    for column in FEATURE_NUMERIC:
        result[column] = pd.to_numeric(result[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for column in FEATURE_CATEGORICAL:
        result[column] = result[column].astype("string").fillna("unknown").astype(str)
    return result


def assign_splits(features: pd.DataFrame, session_catalog: pd.DataFrame | None = None) -> pd.DataFrame:
    """Assign chronological, disjoint whole sessions: train/val/calibration/test."""
    catalog = features if session_catalog is None else session_catalog
    dates = catalog[["session_key", "session_date"]].copy()
    dates["session_date"] = pd.to_datetime(dates["session_date"], utc=True, errors="coerce")
    sessions = dates.groupby("session_key")["session_date"].min().reset_index().sort_values(
        ["session_date", "session_key"], kind="stable").set_index("session_key")["session_date"]
    if len(sessions) < 8:
        raise ValueError("At least eight race sessions required for four disjoint temporal splits")
    n = len(sessions)
    n_test = max(2, int(math.ceil(n * 0.15)))
    n_cal = max(1, int(math.ceil(n * 0.10)))
    n_val = max(2, int(math.ceil(n * 0.15)))
    n_train = n - n_test - n_cal - n_val
    if n_train < 3:
        n_test, n_cal, n_val, n_train = 2, 1, 2, n - 5
    names = ["train"] * n_train + ["validation"] * n_val + ["calibration"] * n_cal + ["test"] * n_test
    mapping = dict(zip(sessions.index, names, strict=True))
    result = features.copy()
    result["split"] = result["session_key"].map(mapping)
    return result


def make_preprocessor(scale: bool = False) -> ColumnTransformer:
    numerical: Any = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    if scale:
        numerical = Pipeline([("impute", numerical), ("scale", StandardScaler())])
    return ColumnTransformer([
        ("numeric", numerical, FEATURE_NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), FEATURE_CATEGORICAL),
    ], sparse_threshold=0.0)


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float | int]:
    error = np.abs(np.asarray(y) - np.asarray(pred))
    return {"n": len(y), "mae_s": float(mean_absolute_error(y, pred)),
            "rmse_s": float(np.sqrt(mean_squared_error(y, pred))),
            "median_absolute_error_s": float(np.median(error)), "p90_absolute_error_s": float(np.quantile(error, .9))}


class CausalBaselineResidual:
    """Transparent pace references expressed as corrections to median-five.

    Drift aligns median-five to its approximate past-lap midpoint. Histories
    with gaps make that alignment approximate; it is not a physical fuel model.
    All constants are declared before validation and no parameters are fitted.
    """
    def __init__(self, kind: str):
        if kind not in {"median3", "last_clean", "drift", "damped_drift"}:
            raise ValueError(f"Unknown causal baseline: {kind}")
        self.kind = kind

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        median = frame["prior_clean_median_5"].to_numpy(float)
        if self.kind == "median3":
            return frame["prior_clean_median_3"].to_numpy(float) - median
        if self.kind == "last_clean":
            return frame["prior_clean_last"].to_numpy(float) - median
        lag = frame["laps_since_clean"].to_numpy(float) + (np.minimum(frame["clean_history_count"].to_numpy(float), 5) - 1) / 2
        projection = np.clip(frame["prior_stint_slope"].to_numpy(float), -.25, .25) * lag
        return projection * (.5 if self.kind == "damped_drift" else 1.)


def _conformal_quantile(scores: np.ndarray, alpha: float = .1) -> float:
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    if len(scores) < 10:
        raise ValueError("At least 10 finite calibration scores required")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    if rank > len(scores):
        raise ValueError("Insufficient calibration observations for requested alpha")
    return float(max(0., np.partition(scores, rank - 1)[rank - 1]))


def predict_bundle(bundle: dict[str, Any], features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    baseline = features["prior_clean_median_5"].to_numpy(float)
    point = baseline + bundle["point"].predict(features[FEATURES]) if bundle["point"] is not None else baseline.copy()
    lower = baseline + bundle["lower"].predict(features[FEATURES])
    upper = baseline + bundle["upper"].predict(features[FEATURES])
    lo, hi = np.minimum(lower, upper), np.maximum(lower, upper)
    return point, lo - bundle["conformal_correction_s"], hi + bundle["conformal_correction_s"]


def train_forecasters(data_path: str | Path, output_dir: str | Path, seed: int = 42,
                      profile: str = "standard", evaluate_test: bool = False) -> dict[str, Any]:
    start = time.monotonic()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ["pace_bundle.joblib", "metrics.json", "test_evaluation.json"]):
        raise FileExistsError("Model directory already contains fitted/evaluated artifacts; use a new run directory")
    source = Path(data_path)
    raw = pd.read_parquet(source)
    features = assign_splits(build_features(raw), raw)
    features.to_parquet(output / "feature_rows.parquet", index=False)
    eligible = features[features["target_eligible"]].copy()
    partitions = {name: eligible[eligible["split"] == name] for name in ["train", "validation", "calibration", "test"]}
    if any(len(frame) < 20 for frame in partitions.values()):
        raise ValueError(f"Insufficient eligible rows per split: { {k: len(v) for k,v in partitions.items()} }")
    train, validation, calibration = (partitions[k] for k in ["train", "validation", "calibration"])
    xt = train[FEATURES]
    yt = train["target_lap_time"].to_numpy(float) - train["prior_clean_median_5"].to_numpy(float)
    xv = validation[FEATURES]
    yv = validation["target_lap_time"].to_numpy(float)
    basev = validation["prior_clean_median_5"].to_numpy(float)
    large = profile == "thorough"
    candidates = {
        "ridge": Pipeline([("features", make_preprocessor(True)), ("model", Ridge(alpha=30.))]),
        "hist_gradient_boosting": Pipeline([("features", make_preprocessor()), ("model", HistGradientBoostingRegressor(
            max_iter=700 if large else 300, max_leaf_nodes=15 if large else 11,
            learning_rate=.05 if large else .08, l2_regularization=10., min_samples_leaf=35,
            early_stopping=False, random_state=seed))]),
        "extra_trees": Pipeline([("features", make_preprocessor()), ("model", ExtraTreesRegressor(
            n_estimators=600 if large else 250, max_depth=20 if large else 15,
            min_samples_leaf=8, max_features=.85, n_jobs=4, random_state=seed))]),
    }
    baseline_models = {"recent_median_baseline": None,
                       **{f"baseline_{kind}": CausalBaselineResidual(kind) for kind in ["median3", "last_clean", "drift", "damped_drift"]}}
    scores: dict[str, Any] = {name: metrics(yv, basev + model.predict(xv) if model is not None else basev)
                              for name, model in baseline_models.items()}
    models: dict[str, Any] = dict(baseline_models)
    best_baseline = min(baseline_models, key=lambda name: scores[name]["mae_s"])
    with threadpool_limits(limits=4):
        for name, model in candidates.items():
            before = time.monotonic()
            model.fit(xt, yt)
            scores[name] = {**metrics(yv, basev + model.predict(xv)), "fit_seconds": time.monotonic() - before}
            models[name] = model
            print(json.dumps({"event": "forecast_fit", "model": name, "validation": scores[name]}), flush=True)
        selected = min(scores, key=lambda name: scores[name]["mae_s"])
        quantiles = []
        for q in [.05, .95]:
            model = Pipeline([("features", make_preprocessor()), ("model", HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=500 if large else 220, max_leaf_nodes=11,
                learning_rate=.06, min_samples_leaf=45, l2_regularization=10.,
                early_stopping=False, random_state=seed))])
            model.fit(xt, yt)
            quantiles.append(model)
    bundle = {"point": models[selected], "lower": quantiles[0], "upper": quantiles[1],
              "conformal_correction_s": 0., "selected_model": selected,
              "best_baseline_name": best_baseline, "best_baseline": baseline_models[best_baseline],
              "features": FEATURES, "seed": seed, "profile": profile,
              "estimand": "clean dry green non-pit lap at lap-start; retrospective archive reconstruction"}
    yc = calibration["target_lap_time"].to_numpy(float)
    _, lc, uc = predict_bundle(bundle, calibration)
    bundle["conformal_correction_s"] = _conformal_quantile(np.maximum(lc - yc, yc - uc))
    joblib.dump(bundle, output / "pace_bundle.joblib", compress=3)
    # Retain candidate estimators for reproducibility and later model analysis.
    joblib.dump(models, output / "candidate_models.joblib", compress=3)
    split_manifest = {name: {"rows": len(frame), "sessions": sorted(int(s) for s in frame["session_key"].unique()),
                             "first_date": str(frame["session_date"].min()), "last_date": str(frame["session_date"].max())}
                      for name, frame in partitions.items()}
    report: dict[str, Any] = {
        "seed": seed, "profile": profile, "dataset_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256((output / "pace_bundle.joblib").read_bytes()).hexdigest(),
        "forecast_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "feature_allowlist": FEATURES, "estimand": bundle["estimand"], "splits": split_manifest,
        "validation_models": scores, "selected_model": selected,
        "best_baseline_name": best_baseline,
        "selection_criterion": "minimum validation MAE; test set excluded from model selection",
        "interval_method": "5th/95th quantile regression + held-out calibration correction; empirical temporal coverage only",
        "conformal_correction_s": bundle["conformal_correction_s"],
        "validation_interval_scope": "retrospective diagnostic after applying a calibration correction fitted on later races; not prospective validation-date coverage",
        "test_status": "locked; not evaluated" if not evaluate_test else "evaluated",
        "limitations": ["Forecasts condition on retrospectively clean laps; incidents are not predicted.",
                        "Archival values can be corrected after the event; arrival timing is reconstructed.",
                        "Effective tyre-age and race-progress effects are confounded; no physical tyre-state measurement.",
                        "Temporal shift breaks exchangeability; nominal interval coverage is not guaranteed."],
    }
    prediction_frames = []
    catalog = assign_splits(raw[["session_key", "session_date"]].drop_duplicates(), raw)
    for name in split_manifest:
        split_manifest[name]["assigned_sessions"] = sorted(int(s) for s in catalog.loc[catalog["split"] == name, "session_key"].unique())
    for name in ["validation", "calibration"] + (["test"] if evaluate_test else []):
        frame = partitions[name]
        point, lo, hi = predict_bundle(bundle, frame)
        y = frame["target_lap_time"].to_numpy(float)
        report[name] = {**metrics(y, point), "interval_coverage": float(np.mean((y >= lo) & (y <= hi))),
                        "mean_interval_width_s": float(np.mean(hi - lo)),
                        "baseline": metrics(y, frame["prior_clean_median_5"].to_numpy(float))}
        base = frame["prior_clean_median_5"].to_numpy(float)
        chosen_baseline = bundle["best_baseline"]
        best_baseline_prediction = base + chosen_baseline.predict(frame[FEATURES]) if chosen_baseline is not None else base
        report[name]["best_baseline"] = {"name": best_baseline, **metrics(y, best_baseline_prediction)}
        saved = frame[["row_id", "session_key", "session_date", "driver_number", "lap_number", "split", "target_lap_time", "prior_clean_median_5"]].copy()
        saved["prediction"] = point
        saved["lower_90"] = lo
        saved["upper_90"] = hi
        saved["best_baseline_prediction"] = best_baseline_prediction
        prediction_frames.append(saved)
    pd.concat(prediction_frames).to_parquet(output / "predictions.parquet", index=False)
    report["elapsed_seconds"] = time.monotonic() - start
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def evaluate_locked_test(data_path: str | Path, model_dir: str | Path) -> dict[str, Any]:
    """Run once after experiment selection; never fit or select a model here."""
    directory = Path(model_dir)
    destination = directory / "test_evaluation.json"
    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    actual_hash = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    if actual_hash != report["dataset_sha256"]:
        raise ValueError("Dataset changed since model fitting; locked test split no longer valid")
    model_hash = hashlib.sha256((directory / "pace_bundle.joblib").read_bytes()).hexdigest()
    if model_hash != report["model_sha256"]:
        raise ValueError("Model artifact changed since fitting")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != report["forecast_source_sha256"]:
        raise ValueError("Forecast implementation changed since fitting; fit a new run before final evaluation")
    if destination.exists():
        cached = json.loads(destination.read_text(encoding="utf-8"))
        if cached.get("model_sha256") != model_hash or cached.get("dataset_sha256") != actual_hash:
            raise ValueError("Cached test evaluation does not match current model and dataset")
        return cached
    raw = pd.read_parquet(data_path)
    features = assign_splits(build_features(raw), raw)
    test = features[(features["split"] == "test") & features["target_eligible"]]
    bundle = joblib.load(directory / "pace_bundle.joblib")
    point, lo, hi = predict_bundle(bundle, test)
    y = test["target_lap_time"].to_numpy(float)
    result = {**metrics(y, point), "interval_coverage": float(np.mean((y >= lo) & (y <= hi))),
              "mean_interval_width_s": float(np.mean(hi - lo)),
              "baseline": metrics(y, test["prior_clean_median_5"].to_numpy(float)),
              "session_metrics": {str(s): metrics(g["target_lap_time"].to_numpy(), point[test["session_key"].to_numpy() == s])
                                  for s, g in test.groupby("session_key")},
              "model_directory": str(directory), "dataset_sha256": actual_hash, "model_sha256": model_hash}
    base = test["prior_clean_median_5"].to_numpy(float)
    chosen_baseline = bundle.get("best_baseline")
    best_base = base + chosen_baseline.predict(test[FEATURES]) if chosen_baseline is not None else base
    result["best_baseline"] = {"name": bundle.get("best_baseline_name", "recent_median_baseline"), **metrics(y, best_base)}
    saved = test[["row_id", "session_key", "driver_number", "lap_number", "target_lap_time", "prior_clean_median_5"]].copy()
    saved["prediction"], saved["lower_90"], saved["upper_90"] = point, lo, hi
    saved["best_baseline_prediction"] = best_base
    saved.to_parquet(directory / "test_predictions.parquet", index=False)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result
