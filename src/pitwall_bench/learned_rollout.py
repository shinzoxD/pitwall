"""Experimental learned-pace rollouts with a single frozen information cutoff.

The supervised one-step predictor is called on recursively generated states.
Future archive rows are evaluation labels only. Future weather/gaps are held at
the initial known values, tyre plans are explicit, and pit/outlap time is supplied
as an assumption. This is not a validated counterfactual full-race simulator.
One-step model bounds are deliberately not presented as multistep intervals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import forecast
from .forecast import FEATURES, assign_splits, build_features
from .point_features import current_features
from . import point_features as point_feature_module
from .pace_artifacts import verify_pace_dependencies


@dataclass(frozen=True)
class VerifiedContext:
    bundle: dict[str, Any]
    laps: pd.DataFrame
    dataset_sha256: str
    model_sha256: str
    model_directory: str


def load_verified_context(model_dir: str | Path, data_path: str | Path) -> VerifiedContext:
    directory, source = Path(model_dir), Path(data_path)
    metadata = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    verify_pace_dependencies(metadata)
    dataset_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    model_hash = hashlib.sha256((directory / "pace_bundle.joblib").read_bytes()).hexdigest()
    if dataset_hash != metadata["dataset_sha256"] or model_hash != metadata["model_sha256"]:
        raise ValueError("Rollout model/dataset fingerprint mismatch")
    if hashlib.sha256(Path(forecast.__file__).read_bytes()).hexdigest() != metadata["forecast_source_sha256"]:
        raise ValueError("Rollout forecast source differs from fitted experiment")
    bundle = joblib.load(directory / "pace_bundle.joblib")
    verify_pace_dependencies(metadata, bundle)
    if bundle["features"] != FEATURES:
        raise ValueError("Rollout feature contract differs from fitted model")
    # Avoid per-lap thread-pool creation for single-row tree inference.
    estimator = getattr(bundle.get("point"), "named_steps", {}).get("model")
    if estimator is not None and hasattr(estimator, "n_jobs"):
        estimator.n_jobs = 1
    return VerifiedContext(bundle, pd.read_parquet(source), dataset_hash, model_hash, str(directory.resolve()))


def recursive_forecast(bundle: dict[str, Any], laps: pd.DataFrame, session_key: int,
                       driver_number: int, start_lap: int, horizon: int = 5,
                       compound_plan: dict[int, str] | None = None,
                       assumed_pit_loss: float = 0., assumed_outlap_penalty: float = 0.) -> pd.DataFrame:
    """Forecast numbered laps starting at start_lap, without reading their outcomes.

    A plan entry {23: "HARD"} means a pit before lap23, tyre age reset to zero.
    Without an entry the current compound continues. Plan costs are externally
    supplied; the learned model forecasts conditional clean racing pace.
    """
    if horizon < 1 or horizon > 100:
        raise ValueError("horizon must be between 1 and 100")
    if not np.isfinite([assumed_pit_loss, assumed_outlap_penalty]).all() or min(assumed_pit_loss, assumed_outlap_penalty) < 0:
        raise ValueError("Assumed pit/outlap costs must be finite and nonnegative")
    plan = {int(key): value.upper() for key, value in (compound_plan or {}).items()}
    if any(value not in {"SOFT", "MEDIUM", "HARD"} for value in plan.values()):
        raise ValueError("Only dry compounds are supported")
    archive = laps[(laps["session_key"] == session_key) & (pd.to_numeric(laps["driver_number"]) == driver_number)].copy()
    target = archive[archive["lap_number"] == start_lap]
    if len(target) != 1:
        raise ValueError("Initial race/driver/lap identity must exist exactly once")
    # Whitelist initial known state. Current outcome and quality are not read.
    current = target.iloc[0]
    cutoff = pd.to_datetime(current["date_start"], utc=True)
    if pd.isna(cutoff):
        raise ValueError("Initial lap-start timestamp unavailable")
    available = pd.to_datetime(archive.get("available_at", archive["lap_end_time"]), utc=True, errors="coerce")
    history = archive.loc[available <= cutoff].copy()
    history = history[pd.to_datetime(history["date_start"], utc=True, errors="coerce") < cutoff]
    history = history[history["lap_number"] < start_lap]
    state_fields = ["session_key", "year", "session_date", "country_name", "circuit_short_name", "driver_number",
                    "compound", "tyre_age", "stint_number", "track_temperature", "air_temperature", "rainfall",
                    "interval", "gap_to_leader", "weather_observed_at", "interval_observed_at",
                    "weather_available_at", "interval_available_at"]
    state = {key: current.get(key, np.nan) for key in state_fields if key in current.index}
    compound = str(state["compound"]).upper()
    if compound not in {"SOFT", "MEDIUM", "HARD"} or not np.isfinite(float(state["tyre_age"])):
        raise ValueError("Initial dry compound and finite tyre age are required")
    age = float(state["tyre_age"])
    stint = float(state.get("stint_number", 1.))
    output = []
    elapsed = 0.
    for step in range(horizon):
        number = start_lap + step
        pit = number in plan
        if pit:
            compound, age, stint = plan[number], 0., stint + 1
        synthetic = {**state, "lap_number": number, "compound": compound, "tyre_age": age,
                     "stint_number": stint, "date_start": cutoff + pd.to_timedelta(elapsed, unit="s"),
                     "lap_duration": np.nan, "lap_end_time": pd.NaT, "available_at": pd.NaT,
                     "is_pit_in_lap": False, "is_pit_out_lap": pit, "is_neutralized": False,
                     "is_generated": True}
        if "is_clean_target" in history:
            synthetic["is_clean_target"] = False
        row = current_features(history, synthetic)
        if len(row) != 1:
            raise ValueError("Insufficient causal clean-lap history for rollout")
        baseline = row["prior_clean_median_5"].to_numpy(float)
        residual = bundle["point"].predict(row[FEATURES]) if bundle["point"] is not None else np.zeros(len(row))
        clean_pace = float((baseline + residual)[0])
        if not np.isfinite(clean_pace) or not 30 < clean_pace < 300:
            raise ValueError("Learned rollout produced invalid/extrapolated lap pace")
        extra = assumed_pit_loss + assumed_outlap_penalty if pit else 0.
        duration = clean_pace + extra
        elapsed += duration
        output.append({"lap_number": number, "compound": compound, "tyre_age": age,
                       "predicted_clean_pace_s": clean_pace, "assumed_pit_extra_s": extra,
                       "predicted_lap_time_s": duration, "cumulative_time_s": elapsed,
                       "generated_state": True})
        # Future state uses this prediction, never an archive target or its clock.
        synthetic.update(lap_duration=duration,
                         lap_end_time=cutoff + pd.to_timedelta(elapsed, unit="s"),
                         available_at=cutoff + pd.to_timedelta(elapsed, unit="s"))
        if "is_clean_target" in history:
            synthetic["is_clean_target"] = not pit
        history = pd.concat([history, pd.DataFrame([synthetic])], ignore_index=True)
        age += 1
    result = pd.DataFrame(output)
    result.attrs["assumptions"] = "Frozen initial weather/gaps; recursively generated pace history; explicit tyre plan and pit/outlap costs; conditional dry/green pace"
    result.attrs["uncertainty"] = "No validated multistep or cumulative-time intervals are asserted"
    return result


def evaluate_recursive(context: VerifiedContext, output_dir: str | Path,
                       horizons: tuple[int, ...] = (1, 3, 5, 10), max_windows: int = 256,
                       seed: int = 571) -> dict:
    """Development validation only, conditional on clean unchanged-tyre windows."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    recurrence_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    point_feature_hash = hashlib.sha256(Path(point_feature_module.__file__).read_bytes()).hexdigest()
    raw = context.laps
    features = assign_splits(build_features(raw), raw)
    candidates = features[features["split"] == "validation"].copy()
    if len(candidates) > max_windows:
        candidates = candidates.sample(max_windows, random_state=seed)
    indexed = raw.set_index(["session_key", "driver_number", "lap_number"])
    if not indexed.index.is_unique:
        raise ValueError("Evaluation dataset has duplicate race/driver/lap identities")
    records, coverage, failures = [], {}, []
    for horizon in horizons:
        eligible = 0
        exclusions = {"missing_laps": 0, "target_quality": 0, "stint_or_compound_change": 0,
                      "tyre_age_discontinuity": 0, "invalid_model_path": 0}
        for current in candidates.itertuples():
            future_ids = [(current.session_key, int(current.driver_number), current.lap_number + offset) for offset in range(horizon)]
            if not all(key in indexed.index for key in future_ids):
                exclusions["missing_laps"] += 1
                continue
            labels = indexed.loc[future_ids]
            # Outcome restrictions are labels selecting the stated estimand;
            # no such conditions gate the forecasting function itself.
            if not labels["is_clean_target"].fillna(False).all() or labels["lap_duration"].isna().any():
                exclusions["target_quality"] += 1
                continue
            if labels["stint_number"].nunique() != 1 or labels["compound"].nunique() != 1:
                exclusions["stint_or_compound_change"] += 1
                continue
            if not np.allclose(np.diff(labels["tyre_age"].to_numpy(float)), 1.):
                exclusions["tyre_age_discontinuity"] += 1
                continue
            eligible += 1
            try:
                path = recursive_forecast(context.bundle, raw, int(current.session_key), int(current.driver_number), int(current.lap_number), horizon)
            except ValueError as error:
                exclusions["invalid_model_path"] += 1
                failures.append({"session_key": int(current.session_key), "driver_number": int(current.driver_number),
                                 "start_lap": int(current.lap_number), "horizon": horizon, "error": str(error)})
                continue
            actual = labels["lap_duration"].to_numpy(float)
            prediction = path["predicted_lap_time_s"].to_numpy(float)
            frozen = np.full(horizon, current.prior_clean_median_5)
            drift = frozen + np.arange(1, horizon + 1) * np.clip(current.prior_stint_slope, -.25, .25)
            records.append({"session_key": int(current.session_key), "driver_number": int(current.driver_number),
                "start_lap": int(current.lap_number), "horizon": horizon,
                "terminal_error_s": float(prediction[-1] - actual[-1]),
                "cumulative_error_s": float(prediction.sum() - actual.sum()),
                "frozen_terminal_error_s": float(frozen[-1] - actual[-1]),
                "frozen_cumulative_error_s": float(frozen.sum() - actual.sum()),
                "drift_terminal_error_s": float(drift[-1] - actual[-1]),
                "drift_cumulative_error_s": float(drift.sum() - actual.sum())})
        coverage[str(horizon)] = {"sampled_candidates": len(candidates), "eligible_windows": eligible,
                                 "eligible_fraction": eligible / len(candidates) if len(candidates) else 0.,
                                 "successful_forecasts": eligible - exclusions["invalid_model_path"], "exclusions": exclusions}
    table = pd.DataFrame(records)
    if table.empty:
        raise ValueError("No eligible recursive validation windows")
    table.to_parquet(output / "recursive_validation.parquet", index=False)
    summary = {}
    for horizon, group in table.groupby("horizon"):
        summary[str(horizon)] = {"windows": len(group), "races": int(group.session_key.nunique()),
            **{name + "_mae": float(group[name].abs().mean()) for name in [
                "terminal_error_s", "cumulative_error_s", "frozen_terminal_error_s", "frozen_cumulative_error_s",
                "drift_terminal_error_s", "drift_cumulative_error_s"]}}
    report = {"model_sha256": context.model_sha256, "dataset_sha256": context.dataset_sha256,
        "recurrence_source_sha256": recurrence_hash,
        "point_feature_source_sha256": point_feature_hash,
        "evaluation_config": {"seed": seed, "max_windows": max_windows, "horizons": list(horizons)},
        "model_directory": context.model_directory, "evaluation": "validation development only; final test untouched",
        "estimand": "retrospectively clean, dry, green, unchanged-stint/compound continuation windows",
        "assumptions": "Frozen initial weather/gaps; future lag features generated recursively; no pit plan in factual evaluation",
        "coverage": coverage, "horizons": summary, "failed_windows": failures,
        "uncertainty": "One-step interval bounds are not promoted to multistep/cumulative intervals"}
    if (hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != recurrence_hash
            or hashlib.sha256(Path(point_feature_module.__file__).read_bytes()).hexdigest() != point_feature_hash):
        raise ValueError("Recurrence source changed during evaluation; use an immutable source snapshot")
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-windows", type=int, default=256)
    args = parser.parse_args()
    context = load_verified_context(args.model_dir, args.data)
    print(json.dumps(evaluate_recursive(context, args.output, max_windows=args.max_windows), indent=2), flush=True)


if __name__ == "__main__":
    main()
