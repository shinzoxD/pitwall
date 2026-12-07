"""Causal five-minute SC/VSC deployment probability research on real archives.

One example is a race-minute, not a driver lap. The target is the occurrence
of a NEW deployment in (decision_time, decision_time + horizon]. Currently
neutralized/suspended windows and incomplete end-of-race horizons are excluded.
No exact crash or deployment time is forecast. Archival timestamps and values
can have publication delay/corrections; zero-latency reconstruction is assumed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .forecast import assign_splits
from .data import control_history
from . import data as data_module

WEATHER_FIELDS = ("track_temperature", "air_temperature", "rainfall", "humidity", "wind_speed")
FEATURE_CATEGORICAL = ["circuit_short_name"]
FEATURE_NUMERIC = [
    "elapsed_minutes", "leader_completed_lap", "completed_lap_records_last_5m",
    "drivers_with_completed_lap_last_5m", "lap_feed_age_seconds", "lap_feed_missing",
    "active_yellow_sectors", "yellow_messages_last_1m", "yellow_messages_last_5m",
    "yellow_messages_last_10m", "seconds_since_last_yellow", "yellow_history_missing",
    "deployments_so_far", "seconds_since_last_deployment", "deployment_history_missing",
    "red_flags_so_far", "weather_age_seconds", "weather_missing",
    *WEATHER_FIELDS, *[f"{field}_missing" for field in WEATHER_FIELDS],
]
FEATURES = FEATURE_CATEGORICAL + FEATURE_NUMERIC
FORBIDDEN_FEATURES = {
    "target", "future_deployments", "target_event_ids", "observed_end", "race_duration",
    "target_available_at", "target_window_end", "session_result", "final_position",
}


@dataclass(frozen=True)
class HazardConfig:
    horizon_seconds: int = 300
    bin_seconds: int = 60
    restart_cooldown_seconds: int = 120
    uncertain_release_cooldown_seconds: int = 180
    seed: int = 42
    bootstrap_replicates: int = 1000
    calibrate: bool = True
    calibration_min_class_count: int = 10
    calibration_method: str = "monotonic_logistic"

    def __post_init__(self):
        if self.horizon_seconds < 1 or self.bin_seconds < 1 or min(self.restart_cooldown_seconds, self.uncertain_release_cooldown_seconds) < 0:
            raise ValueError("Horizon/bin sizes must be positive; restart cooldown nonnegative")
        if self.bootstrap_replicates < 0:
            raise ValueError("Bootstrap count cannot be negative")
        if self.calibration_method != "monotonic_logistic":
            raise ValueError("Only predeclared monotonic logistic calibration is supported")


class MonotonicLogisticCalibrator:
    """Maximum-likelihood sigmoid calibration with slope>=0 and free intercept.

    A negative association on the separate calibration races cannot silently
    reverse rankings. Its constrained optimum can legitimately be a constant.
    """

    def fit(self, logit: np.ndarray, target: np.ndarray) -> "MonotonicLogisticCalibrator":
        from scipy.optimize import minimize
        from scipy.special import expit
        x = np.asarray(logit, dtype=float)
        if x.ndim not in (1, 2) or (x.ndim == 2 and x.shape[1] != 1):
            raise ValueError("Calibration expects one logit per example")
        x = x.reshape(-1)
        y = np.asarray(target, dtype=float).reshape(-1)
        if len(x) != len(y) or len(x) == 0 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Calibration examples must be finite, nonempty and paired")
        if not set(np.unique(y)).issubset({0., 1.}) or len(np.unique(y)) != 2:
            raise ValueError("Calibration requires both binary classes")
        prevalence = float(y.mean())
        constant_intercept = float(np.log(prevalence / (1 - prevalence)))

        def objective(parameters):
            slope, intercept = parameters
            linear = slope * x + intercept
            loss = np.mean(np.logaddexp(0., linear) - y * linear)
            residual = expit(linear) - y
            gradient = np.array([np.mean(residual * x), np.mean(residual)])
            return float(loss), gradient

        result = minimize(objective, np.array([1., constant_intercept - x.mean()]), jac=True,
                          method="L-BFGS-B", bounds=[(0., None), (None, None)],
                          options={"maxiter": 1000, "ftol": 1e-13, "gtol": 1e-9})
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f"Monotonic calibration did not converge: {result.message}")
        slope, intercept = map(float, result.x)
        collapsed = slope <= 1e-7
        if collapsed:
            slope, intercept = 0., constant_intercept
        self.coef_ = np.array([[slope]])
        self.intercept_ = np.array([intercept])
        self.classes_ = np.array([0, 1])
        self.optimization_report_ = {"method": "constrained NLL; L-BFGS-B slope>=0, free intercept",
            "converged": bool(result.success), "iterations": int(result.nit), "slope": slope, "intercept": intercept,
            "collapsed_to_constant": collapsed, "calibration_prevalence": prevalence,
            "nll": objective(np.array([slope, intercept]))[0]}
        return self

    def predict_proba(self, logit: np.ndarray) -> np.ndarray:
        from scipy.special import expit
        x = np.asarray(logit, dtype=float).reshape(-1)
        probability = expit(self.coef_[0, 0] * x + self.intercept_[0])
        return np.column_stack([1 - probability, probability])


def utc(value: Any) -> pd.Timestamp:
    return pd.to_datetime(value, utc=True, errors="coerce", format="mixed")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class ControlTimeline:
    """Control state built in event order; snapshots never inspect later events."""

    def __init__(self, messages: list[dict], restart_cooldown_seconds: int = 120):
        history = control_history(messages)
        self.events = history["deployments"]
        self.snapshots = history["states"]
        self.yellow_times = history["yellow_times"]
        self.start_times = history["starts"]
        self.end_times = history["ends"]
        self.red_times = history["red_times"]
        self.uncertain_releases = history["uncertain_releases"]
        self.restart_cooldown_seconds = restart_cooldown_seconds
        self.times = np.array([entry["date"].value for entry in self.snapshots], dtype=np.int64)
        self.yellow_values = np.array([timestamp.value for timestamp in self.yellow_times], dtype=np.int64)
        self.red_values = np.array([timestamp.value for timestamp in self.red_times], dtype=np.int64)
        self.deployment_values = np.array([event["date"].value for event in self.events], dtype=np.int64)

    def at(self, timestamp: pd.Timestamp) -> dict:
        index = int(np.searchsorted(self.times, timestamp.value, side="right")) - 1
        if index < 0:
            return {"date": pd.NaT, "mode": None, "suspended": False, "active_yellow_sectors": 0}
        return self.snapshots[index].copy()

    def in_restart_cooldown(self, timestamp: pd.Timestamp) -> bool:
        return any(0 <= (timestamp - restart).total_seconds() < self.restart_cooldown_seconds for restart in self.start_times[1:])


def _completed_laps(raw_laps: list[dict]) -> pd.DataFrame:
    records = []
    for lap in raw_laps:
        start = utc(lap.get("date_start"))
        duration = pd.to_numeric(lap.get("lap_duration"), errors="coerce")
        if pd.isna(start) or pd.isna(duration) or not np.isfinite(duration) or duration <= 0:
            continue
        end = start + pd.to_timedelta(float(duration), unit="s")
        records.append({"completed_at": end, "lap_number": lap.get("lap_number", np.nan),
                        "driver_number": lap.get("driver_number")})
    return pd.DataFrame(records, columns=["completed_at", "lap_number", "driver_number"]).sort_values("completed_at")


def _number(value: Any) -> float:
    value = pd.to_numeric(value, errors="coerce")
    return float(value) if pd.notna(value) and np.isfinite(value) else np.nan


def build_race_examples(session: dict, raw: dict[str, list[dict]], config: HazardConfig | None = None,
                        label_targets: bool = True) -> tuple[pd.DataFrame, dict]:
    cfg = config or HazardConfig()
    controls = ControlTimeline(raw.get("race_control", []), cfg.restart_cooldown_seconds)
    laps = _completed_laps(raw.get("laps", []))
    if not controls.start_times or not controls.end_times or laps.empty:
        raise ValueError("Actual start, finish and completed-lap coverage are required")
    start = min(controls.start_times)
    observed_end = min(min(controls.end_times), laps["completed_at"].max())
    if observed_end <= start:
        raise ValueError("Invalid observed race interval")
    weather = sorted([(utc(entry.get("date")), entry) for entry in raw.get("weather", [])
                      if pd.notna(utc(entry.get("date")))], key=lambda entry: entry[0])
    weather_times = np.array([entry[0].value for entry in weather], dtype=np.int64)
    # Explicit conversion avoids assuming pandas datetime storage resolution.
    lap_times = np.array([stamp.value for stamp in laps["completed_at"]], dtype=np.int64)
    end_ns, start_ns = observed_end.value, start.value
    horizon_ns = cfg.horizon_seconds * 1_000_000_000
    bin_ns = cfg.bin_seconds * 1_000_000_000
    rows = []
    excluded = {"incomplete_horizon": 0, "currently_neutralized": 0, "currently_suspended": 0, "restart_cooldown": 0, "uncertain_release_cooldown": 0}
    attempted = 0
    for tick in range(start_ns, end_ns + 1, bin_ns):
        attempted += 1
        timestamp = pd.Timestamp(tick, tz="UTC")
        window_end = timestamp + pd.Timedelta(seconds=cfg.horizon_seconds)
        if tick + horizon_ns > end_ns:
            excluded["incomplete_horizon"] += 1
            continue
        state = controls.at(timestamp)
        if state["suspended"]:
            excluded["currently_suspended"] += 1
            continue
        if state["mode"] is not None:
            excluded["currently_neutralized"] += 1
            continue
        if controls.in_restart_cooldown(timestamp):
            excluded["restart_cooldown"] += 1
            continue
        if any(0 <= (timestamp - release["date"]).total_seconds() < cfg.uncertain_release_cooldown_seconds for release in controls.uncertain_releases):
            excluded["uncertain_release_cooldown"] += 1
            continue
        weather_index = int(np.searchsorted(weather_times, tick, side="right")) - 1
        weather_date, weather_entry = weather[weather_index] if weather_index >= 0 else (pd.NaT, {})
        lap_index = int(np.searchsorted(lap_times, tick, side="right"))
        completed = laps.iloc[:lap_index]
        recent_start = int(np.searchsorted(lap_times, tick - horizon_ns, side="left"))
        recent = laps.iloc[recent_start:lap_index]
        yellow_index = int(np.searchsorted(controls.yellow_values, tick, side="right"))
        deployment_index = int(np.searchsorted(controls.deployment_values, tick, side="right"))
        red_count = int(np.searchsorted(controls.red_values, tick, side="right"))
        row = {
            "row_id": f"{session['session_key']}:{timestamp.isoformat()}", "session_key": int(session["session_key"]),
            "session_date": utc(session["date_start"]), "year": session.get("year"),
            "circuit_short_name": str(session.get("circuit_short_name", "unknown")),
            "decision_time": timestamp, "feature_cutoff": timestamp,
            "target_window_end": window_end, "target_available_at": window_end,
            "elapsed_minutes": (timestamp - start).total_seconds() / 60,
            "leader_completed_lap": _number(completed["lap_number"].max()) if not completed.empty else 0.,
            "completed_lap_records_last_5m": len(recent),
            "drivers_with_completed_lap_last_5m": recent["driver_number"].nunique(),
            "lap_feed_age_seconds": (timestamp - completed.iloc[-1]["completed_at"]).total_seconds() if not completed.empty else np.nan,
            "lap_feed_missing": int(completed.empty), "active_yellow_sectors": state["active_yellow_sectors"],
            "seconds_since_last_yellow": (tick - controls.yellow_values[yellow_index - 1]) / 1e9 if yellow_index else np.nan,
            "yellow_history_missing": int(yellow_index == 0), "deployments_so_far": deployment_index,
            "seconds_since_last_deployment": (tick - controls.deployment_values[deployment_index - 1]) / 1e9 if deployment_index else np.nan,
            "deployment_history_missing": int(deployment_index == 0), "red_flags_so_far": red_count,
            "weather_age_seconds": (timestamp - weather_date).total_seconds() if pd.notna(weather_date) else np.nan,
            "weather_missing": int(weather_index < 0), "weather_observed_at": weather_date,
            "lap_observed_at": completed.iloc[-1]["completed_at"] if not completed.empty else pd.NaT,
            "control_observed_at": state["date"],
        }
        for minutes in (1, 5, 10):
            first = int(np.searchsorted(controls.yellow_values, tick - minutes * 60 * 1_000_000_000, side="left"))
            row[f"yellow_messages_last_{minutes}m"] = yellow_index - first
        for field in WEATHER_FIELDS:
            value = _number(weather_entry.get(field))
            row[field], row[f"{field}_missing"] = value, int(pd.isna(value))
        if label_targets:
            last = int(np.searchsorted(controls.deployment_values, tick + horizon_ns, side="right"))
            future = controls.events[deployment_index:last]
            row["target"] = int(bool(future))
            row["future_deployments"] = len(future)
            row["target_event_ids"] = json.dumps([f"{session['session_key']}:{event['event_id']}" for event in future])
        else:
            row.update(target=np.nan, future_deployments=np.nan, target_event_ids=None)
        rows.append(row)
    frame = pd.DataFrame(rows)
    info = {"session_key": int(session["session_key"]), "actual_start": start.isoformat(),
            "observed_end_for_censoring_only": observed_end.isoformat(), "candidate_bins": attempted,
            "eligible_bins": len(frame), "excluded_bins": excluded,
            "deployment_events": len(controls.events) if label_targets else None,
            "event_types": {kind: sum(event["type"] == kind for event in controls.events) for kind in ("SC", "VSC")} if label_targets else None,
            "target_positive_bins": int(frame["target"].sum()) if label_targets and not frame.empty else None,
            "labels_status": "available" if label_targets else "locked final partition; labels not constructed"}
    return frame, info


def build_dataset(data_dir: str | Path, output_dir: str | Path,
                  config: HazardConfig | None = None, include_test_labels: bool = False) -> tuple[pd.DataFrame, dict]:
    cfg, data_dir, output = config or HazardConfig(), Path(data_dir), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    catalog_path = data_dir / "selected_sessions.json"
    sessions = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog = pd.DataFrame([{"session_key": int(session["session_key"]), "session_date": utc(session["date_start"])} for session in sessions])
    mapping = assign_splits(catalog)
    split_map = dict(zip(mapping["session_key"], mapping["split"], strict=True))
    frames, race_reports, sources = [], [], []
    for session in sessions:
        key = int(session["session_key"])
        raw = {}
        for endpoint in ("race_control", "weather", "laps"):
            path = data_dir / "raw" / str(session["year"]) / str(key) / f"{endpoint}.json"
            metadata = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
            digest = file_hash(path)
            if digest != metadata["sha256"]:
                raise ValueError(f"Raw source changed: {path}")
            raw[endpoint] = json.loads(path.read_text(encoding="utf-8"))
            sources.append({**metadata, "verified_sha256": digest})
        frame, report = build_race_examples(session, raw, cfg, label_targets=include_test_labels or split_map[key] != "test")
        frame["split"] = split_map[key]
        frames.append(frame)
        race_reports.append({**report, "split": split_map[key]})
    examples = pd.concat(frames, ignore_index=True).sort_values(["session_date", "session_key", "decision_time"]).reset_index(drop=True)
    if examples.duplicated(["session_key", "decision_time"]).any():
        raise ValueError("Duplicate race-minute examples")
    for column in ("weather_observed_at", "lap_observed_at", "control_observed_at"):
        if (examples[column] > examples["feature_cutoff"]).any():
            raise ValueError(f"Future information in {column}")
    control_hash = file_hash(Path(data_module.__file__))
    fingerprint = hashlib.sha256(json.dumps({"catalog": file_hash(catalog_path), "sources": [entry["verified_sha256"] for entry in sources],
        "control_source_sha256": control_hash, "hazard_source_sha256": file_hash(Path(__file__)), "config": asdict(cfg)}, sort_keys=True).encode()).hexdigest()
    manifest = {"source": "real OpenF1 historical race-control/weather/lap archives", "dataset_fingerprint": fingerprint,
        "session_catalog_sha256": file_hash(catalog_path), "source_assets": sources, "config": asdict(cfg),
        "control_source_sha256": control_hash,
        "split_map": {str(key): value for key, value in split_map.items()}, "races": race_reports,
        "features": FEATURES, "target": "any new SC/VSC deployment in (t,t+300s] with fully observed horizon",
        "state_scope": "observed running outside SC/VSC/red/suspension and restart cooldown; local yellow permitted",
        "timestamp_assumption": "zero-latency event-time archive reconstruction; original arrival/correction history is unavailable",
        "test_status": "labels constructed only by explicit final-evaluation route" if include_test_labels else "locked; labels not constructed and probabilities not evaluated"}
    examples.to_parquet(output / "examples.parquet", index=False)
    write_json(output / "dataset_manifest.json", manifest)
    return examples, manifest


def preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())])
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("numeric", numeric, FEATURE_NUMERIC), ("circuit", categorical, FEATURE_CATEGORICAL)], sparse_threshold=0.)


def probability_metrics(target: np.ndarray, probability: np.ndarray) -> dict:
    target = np.asarray(target, dtype=int)
    probability = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    both = len(np.unique(target)) == 2
    return {"n": len(target), "positive_windows": int(target.sum()), "prevalence": float(target.mean()),
            "brier": float(brier_score_loss(target, probability)), "log_loss": float(log_loss(target, probability, labels=[0, 1])),
            "pr_auc_average_precision": float(average_precision_score(target, probability)) if target.sum() else None,
            "roc_auc": float(roc_auc_score(target, probability)) if both else None,
            "mean_probability": float(probability.mean())}


def race_cluster_intervals(frame: pd.DataFrame, probability: np.ndarray, baseline: np.ndarray,
                           replicates: int = 1000, seed: int = 42) -> dict:
    sessions = sorted(frame["session_key"].unique())
    indices = [np.flatnonzero(frame["session_key"].to_numpy() == session) for session in sessions]
    y = frame["target"].to_numpy(int)
    probability, baseline = np.asarray(probability), np.asarray(baseline)
    values = {"brier": [], "log_loss": [], "pr_auc_average_precision": [], "roc_auc": [], "brier_difference_vs_training_prevalence": []}
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        sampled = rng.integers(len(indices), size=len(indices))
        index = np.concatenate([indices[i] for i in sampled])
        score = probability_metrics(y[index], probability[index])
        base = probability_metrics(y[index], baseline[index])
        values["brier"].append(score["brier"])
        values["log_loss"].append(score["log_loss"])
        for name in ("pr_auc_average_precision", "roc_auc"):
            if score[name] is not None:
                values[name].append(score[name])
        values["brier_difference_vs_training_prevalence"].append(score["brier"] - base["brier"])
    intervals = {name: [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))] if samples else None
                 for name, samples in values.items()} if replicates else {}
    return {"races": len(sessions), "bootstrap_replicates": replicates, "intervals_95_percentile": intervals,
            "valid_replicates": {name: len(samples) for name, samples in values.items()},
            "resampling_unit": "whole race; overlapping five-minute windows remain together",
            "point_brier_difference": float(np.mean((y - probability) ** 2) - np.mean((y - baseline) ** 2)),
            "limitations": "descriptive validation uncertainty after model selection; few races, not confirmatory independent intervals"}


def _raw_probability(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    if bundle["model"] is None:
        return np.full(len(frame), bundle["training_prevalence"], dtype=float)
    return bundle["model"].predict_proba(frame[FEATURES])[:, 1]


def predict_probabilities(bundle: dict, frame: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
    probability = np.clip(_raw_probability(bundle, frame), 1e-6, 1 - 1e-6)
    if calibrated and bundle.get("calibrator") is not None:
        logit = np.log(probability / (1 - probability)).reshape(-1, 1)
        probability = bundle["calibrator"].predict_proba(logit)[:, 1]
    return np.clip(probability, 1e-6, 1 - 1e-6)


def train_hazard(data_dir: str | Path, output_dir: str | Path, config: HazardConfig | None = None,
                 quality_release: str | Path | None = None) -> dict:
    cfg, output = config or HazardConfig(), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists() or (output / "hazard_bundle.joblib").exists():
        raise FileExistsError("Use a fresh hazard run directory")
    source_hash = file_hash(Path(__file__))
    release = None
    if quality_release is not None:
        release = json.loads(Path(quality_release).read_text(encoding="utf-8"))
        if not release.get("ready_for_training") or release.get("control_source_sha256") != file_hash(Path(data_module.__file__)):
            raise ValueError("Hazard training requires the released shared control-parser source")
        if release.get("catalog_sha256") != file_hash(Path(data_dir) / "selected_sessions.json"):
            raise ValueError("Hazard raw-session catalog differs from the released70-race catalog")
    started = time.monotonic()
    examples, manifest = build_dataset(data_dir, output, cfg)
    partitions = {name: examples[examples["split"] == name].copy() for name in ("train", "validation", "calibration", "test")}
    train, validation, calibration = (partitions[name] for name in ("train", "validation", "calibration"))
    if any(len(frame) < 20 for frame in (train, validation, calibration)) or train["target"].nunique() < 2:
        raise ValueError("Insufficient observed labelled training/validation/calibration windows")
    prevalence = float(train["target"].mean())
    models = {"training_prevalence": None,
        "logistic_regression": Pipeline([("features", preprocessor()), ("model", LogisticRegression(C=.1, max_iter=2000, random_state=cfg.seed))]),
        "small_hist_gradient_boosting": Pipeline([("features", preprocessor()), ("model", HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=7, min_samples_leaf=80, learning_rate=.05,
            l2_regularization=20., early_stopping=False, random_state=cfg.seed))])}
    yv = validation["target"].to_numpy(int)
    validation_scores, validation_predictions = {}, {}
    with threadpool_limits(limits=2):
        for name, model in models.items():
            before = time.monotonic()
            if model is not None:
                model.fit(train[FEATURES], train["target"].astype(int))
                probability = model.predict_proba(validation[FEATURES])[:, 1]
            else:
                probability = np.full(len(validation), prevalence)
            validation_predictions[name] = probability
            validation_scores[name] = {**probability_metrics(yv, probability), "fit_seconds": time.monotonic() - before}
            print(json.dumps({"event": "hazard_fit", "model": name, "validation": validation_scores[name]}), flush=True)
    selected = min(models, key=lambda name: (validation_scores[name]["brier"], validation_scores[name]["log_loss"]))
    bundle = {"model": models[selected], "calibrator": None, "selected_model": selected,
              "training_prevalence": prevalence, "features": FEATURES, "config": asdict(cfg),
              "dataset_fingerprint": manifest["dataset_fingerprint"], "hazard_source_sha256": source_hash,
              "estimand": "SC/VSC deployment probability over next five minutes conditional on currently observed eligible race state"}
    before_calibration = predict_probabilities(bundle, calibration, calibrated=False)
    counts = calibration["target"].value_counts()
    if cfg.calibrate and min(int(counts.get(0, 0)), int(counts.get(1, 0))) >= cfg.calibration_min_class_count:
        z = np.log(before_calibration / (1 - before_calibration)).reshape(-1, 1)
        calibrator = MonotonicLogisticCalibrator()
        with threadpool_limits(limits=2):
            calibrator.fit(z, calibration["target"].astype(int))
        bundle["calibrator"] = calibrator
        calibration_status = "Monotonic logistic calibration fitted on separate calibration races after validation-only model choice"
        if calibrator.optimization_report_["collapsed_to_constant"]:
            calibration_status += "; slope0 optimum collapses to calibration-set prevalence, indicating weak/negative held-out ranking"
    else:
        calibration_status = "not fitted: disabled or insufficient calibration examples in one class"
    joblib.dump(bundle, output / "hazard_bundle.joblib", compress=3)
    joblib.dump(models, output / "candidate_models.joblib", compress=3)
    baseline = validation_predictions["training_prevalence"]
    uncertainty = race_cluster_intervals(validation, validation_predictions[selected], baseline, cfg.bootstrap_replicates, cfg.seed)
    per_race = {}
    for session, frame in validation.groupby("session_key"):
        index = np.flatnonzero(validation["session_key"].to_numpy() == session)
        per_race[str(int(session))] = probability_metrics(frame["target"].to_numpy(int), validation_predictions[selected][index])
    saved = validation[["row_id", "session_key", "decision_time", "target_available_at", "target", "target_event_ids"]].copy()
    for name, probability in validation_predictions.items():
        saved[name] = probability
    saved.to_parquet(output / "validation_predictions.parquet", index=False)
    calibration_saved = calibration[["row_id", "session_key", "decision_time", "target", "target_event_ids"]].copy()
    calibration_saved["uncalibrated_probability"] = before_calibration
    calibration_saved["calibrated_probability"] = predict_probabilities(bundle, calibration)
    calibration_saved.to_parquet(output / "calibration_predictions.parquet", index=False)
    split_report = {}
    for name, frame in partitions.items():
        report = {"rows": len(frame), "sessions": sorted(frame["session_key"].unique().astype(int).tolist())}
        if name != "test":
            event_ids = {event for encoded in frame["target_event_ids"] for event in json.loads(encoded)}
            race_reports = [race for race in manifest["races"] if race["split"] == name]
            report.update(positive_windows=int(frame["target"].sum()), prevalence=float(frame["target"].mean()),
                          unique_deployments_covered_by_eligible_windows=len(event_ids),
                          source_deployment_events=sum(race["deployment_events"] for race in race_reports),
                          races_with_source_deployments=sum(race["deployment_events"] > 0 for race in race_reports))
        else:
            report["labels_status"] = "locked; not constructed"
        split_report[name] = report
    difference = uncertainty["point_brier_difference"]
    interval = uncertainty["intervals_95_percentile"].get("brier_difference_vs_training_prevalence")
    finding = ("Selected validation model improves point-estimate Brier score; uncertainty must be considered" if difference < 0 else
               "No validation Brier improvement over the constant training-prevalence baseline")
    if interval and interval[0] <= 0 <= interval[1]:
        finding += "; paired race-cluster interval includes zero"
    metrics_report = {"config": asdict(cfg), "dataset_fingerprint": manifest["dataset_fingerprint"],
        "hazard_source_sha256": source_hash, "model_sha256": file_hash(output / "hazard_bundle.joblib"),
        "control_source_sha256": manifest["control_source_sha256"], "quality_release": release,
        "feature_allowlist": FEATURES, "splits": split_report, "validation_models": validation_scores,
        "selected_model": selected, "selection_criterion": "minimum validation Brier, then log loss; no final-test inspection",
        "validation_cluster_uncertainty": uncertainty, "validation_session_metrics": per_race,
        "calibration_status": calibration_status,
        "calibration_parameters": bundle["calibrator"].optimization_report_ if bundle["calibrator"] is not None else None,
        "calibration_apparent_only": {"uncalibrated": probability_metrics(calibration["target"].to_numpy(int), before_calibration),
                                      "calibrated": probability_metrics(calibration["target"].to_numpy(int), calibration_saved["calibrated_probability"].to_numpy())},
        "calibration_warning": "calibrated probabilities are evaluated on their calibration fitting data here, not an independent performance claim",
        "finding": finding, "test_status": "locked; labels/predictions not evaluated",
        "elapsed_seconds": time.monotonic() - started,
        "limitations": ["Only70 historical races; adjacent five-minute labels overlap and events are rare.",
                        "Zero-latency corrected archives do not reproduce original live publication timing.",
                        "Current yellow flags can make this a short-term response forecast, not advance crash prediction.",
                        "Fully observed horizons and currently eligible race states define conditional selection.",
                        "Control-feed completeness is assumed from the archived source, not independently certified.",
                        "Circuit/time/weather associations do not establish causal crash risk.",
                        "Final-test probability quality remains unknown until a separately frozen evaluation."]}
    write_json(output / "metrics.json", metrics_report)
    print(json.dumps({"event": "hazard_complete", "selected_model": selected, "finding": finding}), flush=True)
    return metrics_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/hazard/seed42"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--no-calibration", action="store_true")
    parser.add_argument("--quality-release", type=Path, help="Require a ready parser/data quality release with matching source/catalog hashes")
    args = parser.parse_args()
    report = train_hazard(args.data_dir, args.output, HazardConfig(seed=args.seed,
        bootstrap_replicates=args.bootstrap_replicates, calibrate=not args.no_calibration), args.quality_release)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    # Train through the canonical import so custom estimators are pickled as
    # pitwall_bench.hazard.*, never the transient CLI's __main__ namespace.
    from .hazard import main as package_main
    package_main()
