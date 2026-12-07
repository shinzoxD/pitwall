"""Direct conditional clean-pace forecasts at known future horizons.

Current causal features plus the requested horizon predict terminal-lap pace and
average pace over the window. Future records provide labels/eligibility only.
These are unchanged-stint continuation forecasts, not pit-transition models or
coherent sampled race trajectories. No multihorizon interval is asserted.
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
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from . import forecast
from .forecast import FEATURE_CATEGORICAL, FEATURE_NUMERIC, FEATURES, assign_splits, build_features


DIRECT_FEATURES = FEATURES + ["horizon"]
METHOD_VERSION = "direct_clean_continuation_v1"


@dataclass(frozen=True)
class DirectConfig:
    seed: int = 42
    horizons: tuple[int, ...] = tuple(range(1, 11))
    max_train_rows: int = 160_000
    cpu_threads: int = 2
    hgb_iterations: int = 150
    extra_trees: int = 100
    tree_max_depth: int = 16
    tree_min_leaf: int = 30

    def __post_init__(self):
        if not self.horizons or any(not isinstance(h, int) or not 1 <= h <= 10 for h in self.horizons):
            raise ValueError("Requested horizons must be integers between 1 and 10")
        if len(set(self.horizons)) != len(self.horizons):
            raise ValueError("Horizons must be unique")
        if min(self.max_train_rows, self.cpu_threads, self.hgb_iterations, self.extra_trees,
               self.tree_max_depth, self.tree_min_leaf) < 1:
            raise ValueError("Training sizes and CPU limits must be positive")


def _fingerprints() -> dict[str, str]:
    return {"forecast.py": hashlib.sha256(Path(forecast.__file__).read_bytes()).hexdigest(),
            "direct_horizon.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def build_horizon_examples(laps: pd.DataFrame, horizons: tuple[int, ...] = tuple(range(1, 11)),
                           partitions: tuple[str, ...] = ("train", "validation")) -> tuple[pd.DataFrame, dict]:
    """Build explicit-input examples; calibration/final-test labels stay unused.

    Eligibility is retrospective: every numbered target lap must be clean and
    continue the same tyre stint/age sequence. It never enters model inputs.
    Split boundaries use the complete raw session catalog before filtering.
    """
    DirectConfig(horizons=horizons)
    if set(partitions) - {"train", "validation"}:
        raise ValueError("This development builder does not expose calibration/final-test targets")
    required = {"session_key", "session_date", "driver_number", "lap_number", "lap_duration",
                "compound", "stint_number", "tyre_age"}
    if required - set(laps):
        raise ValueError(f"Missing source fields: {sorted(required - set(laps))}")
    raw = laps.copy(deep=True)
    raw["driver_number"] = pd.to_numeric(raw["driver_number"], errors="raise").astype(int)
    raw["lap_number"] = pd.to_numeric(raw["lap_number"], errors="raise").astype(int)
    if raw.duplicated(["session_key", "driver_number", "lap_number"]).any():
        raise ValueError("Duplicate race/driver/lap identity in source")
    catalog = raw[["session_key", "session_date"]].drop_duplicates()
    assignment = assign_splits(catalog, session_catalog=catalog)
    mapping = assignment.set_index("session_key")["split"].to_dict()
    allowed = {session for session, split in mapping.items() if split in partitions}
    selected_raw = raw.loc[raw["session_key"].isin(allowed)].copy()
    features = build_features(selected_raw)
    features["split"] = features["session_key"].map(mapping)
    lookup: dict[tuple[int, int], dict[int, dict]] = {}
    for record in selected_raw.to_dict("records"):
        record["_clean_label"] = forecast._clean(record)
        lookup.setdefault((int(record["session_key"]), int(record["driver_number"])), {})[int(record["lap_number"])] = record
    records, coverage = [], {}
    for split in partitions:
        origins = features.loc[features["split"].eq(split)]
        coverage[split] = {str(h): {"candidate_origins": len(origins), "eligible_windows": 0,
            "missing_laps": 0, "target_quality": 0, "stint_or_compound_change": 0,
            "tyre_age_discontinuity": 0, "invalid_labels": 0} for h in horizons}
        for current in origins.to_dict("records"):
            session, driver, start = int(current["session_key"]), int(current["driver_number"]), int(current["lap_number"])
            source = lookup[(session, driver)]
            future = [source.get(start + offset) for offset in range(max(horizons))]
            base = float(current["prior_clean_median_5"])
            for horizon in horizons:
                counts = coverage[split][str(horizon)]
                window = future[:horizon]
                if any(row is None for row in window):
                    counts["missing_laps"] += 1
                    continue
                if not all(row["_clean_label"] for row in window):
                    counts["target_quality"] += 1
                    continue
                if any(row["compound"] != current["compound"] or
                       row["stint_number"] != window[0]["stint_number"] for row in window):
                    counts["stint_or_compound_change"] += 1
                    continue
                ages = np.asarray([row["tyre_age"] for row in window], dtype=float)
                if not np.isfinite(ages).all() or not np.allclose(ages, ages[0] + np.arange(horizon), atol=1e-8, rtol=0):
                    counts["tyre_age_discontinuity"] += 1
                    continue
                labels = np.asarray([row["lap_duration"] for row in window], dtype=float)
                if not np.isfinite(labels).all() or not np.isfinite(base):
                    counts["invalid_labels"] += 1
                    continue
                record = {name: current[name] for name in FEATURES}
                record.update(horizon=horizon, origin_row_id=current["row_id"], session_key=session,
                    driver_number=str(driver), start_lap=start, session_date=current["session_date"],
                    prediction_time=current["prediction_time"], split=split,
                    target_terminal_lap_time_s=float(labels[-1]), target_average_pace_s=float(labels.mean()),
                    target_cumulative_time_s=float(labels.sum()),
                    terminal_delta_s=float(labels[-1] - base), average_delta_s=float(labels.mean() - base))
                records.append(record)
                counts["eligible_windows"] += 1
    if not records:
        raise ValueError("No eligible unchanged-stint clean continuation windows")
    return pd.DataFrame(records).sort_values(["session_date", "session_key", "driver_number", "start_lap", "horizon"]).reset_index(drop=True), coverage


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
         FEATURE_NUMERIC + ["horizon"]),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
         FEATURE_CATEGORICAL),
    ], remainder="drop", sparse_threshold=0.)


def _sample_training(frame: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    if len(frame) <= cap:
        return frame.copy()
    groups = list(frame.groupby(["session_key", "horizon"], sort=True))
    if cap < len(groups):
        raise ValueError("Training cap must permit at least one row per event/horizon group")
    quota = cap // len(groups)
    rng = np.random.default_rng(seed)
    indexes = []
    for _, group in groups:
        indexes.extend(rng.choice(group.index.to_numpy(), size=min(quota, len(group)), replace=False))
    return frame.loc[sorted(indexes)].copy()


def _residual(bundle: dict, target: str, frame: pd.DataFrame) -> np.ndarray:
    choice = bundle["selected"][target]
    horizon = frame["horizon"].to_numpy(float)
    if choice == "frozen":
        return np.zeros(len(frame))
    if choice in {"drift", "aligned_drift"}:
        slope = frame["prior_stint_slope"].to_numpy(float).clip(-.25, .25)
        if choice == "drift":
            distance = horizon if target == "terminal" else (horizon + 1) / 2
        else:
            # For contiguous history, median5 refers to two laps before the
            # last clean lap. Missing/irregular history makes this an explicit
            # approximation; no future timestamps or observations are used.
            lag = frame["laps_since_clean"].to_numpy(float) + (
                np.minimum(frame["clean_history_count"].to_numpy(float), 5) - 1) / 2
            distance = lag + (horizon - 1 if target == "terminal" else (horizon - 1) / 2)
        return slope * distance
    return np.asarray(bundle["models"][target][choice].predict(frame[DIRECT_FEATURES]), dtype=float)


def predict_direct(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Predict prefix statistics, not a joint sampled future trajectory."""
    if bundle.get("method_version") != METHOD_VERSION or bundle.get("features") != DIRECT_FEATURES:
        raise ValueError("Direct-horizon model feature/method identity mismatch")
    horizon = frame["horizon"].to_numpy(float)
    allowed = np.asarray(bundle["horizons"])
    if not np.isfinite(horizon).all() or not np.isin(horizon, allowed).all():
        raise ValueError("Requested horizon is outside the fitted contract")
    baseline = frame["prior_clean_median_5"].to_numpy(float)
    terminal = baseline + _residual(bundle, "terminal", frame)
    average = baseline + _residual(bundle, "average", frame)
    average = np.where(horizon == 1, terminal, average)
    if not np.isfinite(np.r_[terminal, average]).all() or min(terminal.min(), average.min()) <= 0:
        raise ValueError("Direct-horizon model produced an invalid pace")
    slope = frame["prior_stint_slope"].to_numpy(float).clip(-.25, .25)
    lag = frame["laps_since_clean"].to_numpy(float) + (
        np.minimum(frame["clean_history_count"].to_numpy(float), 5) - 1) / 2
    return pd.DataFrame({"predicted_terminal_lap_time_s": terminal,
        "predicted_average_pace_s": average, "predicted_cumulative_time_s": horizon * average,
        "frozen_terminal_s": baseline, "frozen_cumulative_s": horizon * baseline,
        "drift_terminal_s": baseline + horizon * slope,
        "drift_cumulative_s": horizon * baseline + slope * horizon * (horizon + 1) / 2,
        "aligned_drift_terminal_s": baseline + slope * (lag + horizon - 1),
        "aligned_drift_cumulative_s": horizon * baseline + slope * horizon * (lag + (horizon - 1) / 2)}, index=frame.index)


def score_predictions(frame: pd.DataFrame, prediction: pd.DataFrame) -> dict:
    results = {}
    for horizon, group in frame.groupby("horizon"):
        p = prediction.loc[group.index]
        terminal = p["predicted_terminal_lap_time_s"] - group["target_terminal_lap_time_s"]
        cumulative = p["predicted_cumulative_time_s"] - group["target_cumulative_time_s"]
        results[str(int(horizon))] = {"windows": len(group), "races": int(group.session_key.nunique()),
            "terminal_mae_s": float(terminal.abs().mean()), "cumulative_mae_s": float(cumulative.abs().mean()),
            "average_pace_mae_s": float((cumulative / horizon).abs().mean()),
            "frozen_terminal_mae_s": float((p.frozen_terminal_s - group.target_terminal_lap_time_s).abs().mean()),
            "frozen_cumulative_mae_s": float((p.frozen_cumulative_s - group.target_cumulative_time_s).abs().mean()),
            "drift_terminal_mae_s": float((p.drift_terminal_s - group.target_terminal_lap_time_s).abs().mean()),
            "drift_cumulative_mae_s": float((p.drift_cumulative_s - group.target_cumulative_time_s).abs().mean()),
            "aligned_drift_terminal_mae_s": float((p.aligned_drift_terminal_s - group.target_terminal_lap_time_s).abs().mean()),
            "aligned_drift_cumulative_mae_s": float((p.aligned_drift_cumulative_s - group.target_cumulative_time_s).abs().mean())}
    return results


def train_direct_horizon(data_path: str | Path, output_dir: str | Path,
                          config: DirectConfig | None = None) -> dict:
    cfg = config or DirectConfig()
    started = time.monotonic()
    source, output = Path(data_path), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("metrics.json", "direct_bundle.joblib")):
        raise FileExistsError("Direct-horizon run already fitted; use a new experiment directory")
    fingerprints = _fingerprints()
    dataset_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    examples, coverage = build_horizon_examples(pd.read_parquet(source), cfg.horizons)
    examples.to_parquet(output / "examples.parquet", index=False)
    training = _sample_training(examples.loc[examples.split.eq("train")], cfg.max_train_rows, cfg.seed)
    validation = examples.loc[examples.split.eq("validation")].copy()
    if min(len(training), len(validation)) < 20:
        raise ValueError("Insufficient training/validation continuation windows")
    training[["origin_row_id", "session_key", "start_lap", "horizon"]].to_csv(output / "training_selection.csv", index=False)
    weights = training["horizon"].map(training.groupby("horizon").size()).rdiv(len(training) / training.horizon.nunique()).to_numpy(float)
    models: dict[str, dict[str, Any]] = {"terminal": {}, "average": {}}
    bundle = {"method_version": METHOD_VERSION, "features": DIRECT_FEATURES,
              "horizons": list(cfg.horizons), "selected": {"terminal": "frozen", "average": "frozen"},
              "models": models}
    candidate_scores = {}
    with threadpool_limits(limits=cfg.cpu_threads):
        for target, label in (("terminal", "terminal_delta_s"), ("average", "average_delta_s")):
            candidates = {
                "hgb": Pipeline([("features", _preprocessor()), ("model", HistGradientBoostingRegressor(
                    max_iter=cfg.hgb_iterations, max_leaf_nodes=15, min_samples_leaf=80,
                    l2_regularization=10., learning_rate=.06, early_stopping=False, random_state=cfg.seed))]),
                "extra_trees": Pipeline([("features", _preprocessor()), ("model", ExtraTreesRegressor(
                    n_estimators=cfg.extra_trees, max_depth=cfg.tree_max_depth, min_samples_leaf=cfg.tree_min_leaf,
                    max_features=.85, bootstrap=True, max_samples=.7, n_jobs=cfg.cpu_threads, random_state=cfg.seed))]),
            }
            for name, model in candidates.items():
                before = time.monotonic()
                model.fit(training[DIRECT_FEATURES], training[label], model__sample_weight=weights)
                models[target][name] = model
                print(json.dumps({"event": "direct_fit", "target": target, "model": name,
                                  "training_rows": len(training), "fit_seconds": time.monotonic() - before}), flush=True)
            candidate_scores[target] = {}
            for choice in ("frozen", "drift", "aligned_drift", *candidates):
                bundle["selected"][target] = choice
                predicted = predict_direct(bundle, validation)
                per_horizon = score_predictions(validation, predicted)
                metric = "terminal_mae_s" if target == "terminal" else "average_pace_mae_s"
                candidate_scores[target][choice] = float(np.mean([row[metric] for row in per_horizon.values()]))
            bundle["selected"][target] = min(candidate_scores[target], key=candidate_scores[target].get)
    predicted = predict_direct(bundle, validation)
    saved = validation[["origin_row_id", "session_key", "driver_number", "start_lap", "session_date", "horizon",
        "target_terminal_lap_time_s", "target_average_pace_s", "target_cumulative_time_s"]].copy()
    saved = saved.join(predicted)
    saved.to_parquet(output / "validation_predictions.parquet", index=False)
    joblib.dump(bundle, output / "direct_bundle.joblib", compress=3)
    if fingerprints != _fingerprints() or dataset_hash != hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError("Source or input dataset changed during fitting; fit from a frozen snapshot")
    report = {"method_version": METHOD_VERSION, "config": asdict(cfg), "dataset_sha256": dataset_hash,
        "model_sha256": hashlib.sha256((output / "direct_bundle.joblib").read_bytes()).hexdigest(),
        "validation_predictions_sha256": hashlib.sha256((output / "validation_predictions.parquet").read_bytes()).hexdigest(),
        "examples_sha256": hashlib.sha256((output / "examples.parquet").read_bytes()).hexdigest(),
        "training_selection_sha256": hashlib.sha256((output / "training_selection.csv").read_bytes()).hexdigest(),
        "source_sha256": fingerprints, "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "training_rows_available": int(examples.split.eq("train").sum()), "training_rows_used": len(training),
        "validation_rows": len(validation), "selected": bundle["selected"], "candidate_scores": candidate_scores,
        "selection": "separate terminal/average models, minimum macro-average per-horizon validation MAE; horizon1 average equals terminal",
        "sampling": "deterministic event/horizon quota up to row cap; equal-horizon training weights",
        "validation": score_predictions(validation, predicted), "coverage": coverage,
        "test_status": "locked; neither calibration nor final-test labels used for fitting/selection/scoring",
        "estimand": "retrospectively clean unchanged-stint, compound and continuous-age numbered-lap continuation windows",
        "limitations": ["Direct terminal and prefix-average forecasts are separate summaries, not a coherent sampled lap trajectory.",
            "Forecasts condition on continuation without a pit, caution, rain transition or source-quality violation.",
            "Current weather/gaps are input; actual future weather, tyre changes, timing and targets are excluded.",
            "Aligned drift approximates the median-history reference assuming contiguous prior clean observations.",
            "Overlapping windows are dependent; significance requires race-cluster uncertainty and an untouched final test.",
            "No calibrated multihorizon or cumulative-time interval is asserted."],
        "elapsed_seconds": time.monotonic() - started}
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def load_direct_bundle(model_dir: str | Path, data_path: str | Path) -> dict:
    directory = Path(model_dir)
    metadata = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    if hashlib.sha256(Path(data_path).read_bytes()).hexdigest() != metadata["dataset_sha256"]:
        raise ValueError("Direct-horizon dataset fingerprint mismatch")
    artifact = directory / "direct_bundle.joblib"
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != metadata["model_sha256"]:
        raise ValueError("Direct-horizon model fingerprint mismatch")
    if _fingerprints() != metadata["source_sha256"]:
        raise ValueError("Direct-horizon source differs; use the frozen fitted implementation")
    bundle = joblib.load(artifact)
    if bundle.get("features") != DIRECT_FEATURES or bundle.get("method_version") != METHOD_VERSION:
        raise ValueError("Direct-horizon feature/method contract mismatch")
    return bundle


def compare_recursive_validation(model_dir: str | Path, data_path: str | Path,
                                 recursive_report: str | Path, output_dir: str | Path) -> dict:
    """Compare on the exact overlap of verified validation origin/horizon keys.

    The recursive reference must use the same corpus. Frozen/drift error parity
    additionally checks target/baseline alignment rather than trusting keys alone.
    Negative paired error differences favor the direct forecast.
    """
    directory, reference_path, output = Path(model_dir), Path(recursive_report), Path(output_dir)
    load_direct_bundle(directory, data_path)
    metadata = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if reference["dataset_sha256"] != metadata["dataset_sha256"]:
        raise ValueError("Recursive/direct comparison requires identical dataset identity")
    if "validation" not in reference.get("evaluation", "").lower():
        raise ValueError("Only development validation comparisons are permitted")
    prediction_path = directory / "validation_predictions.parquet"
    if hashlib.sha256(prediction_path.read_bytes()).hexdigest() != metadata["validation_predictions_sha256"]:
        raise ValueError("Direct validation prediction artifact changed")
    own = pd.read_parquet(prediction_path)
    cases_path = reference_path.parent / "recursive_validation.parquet"
    cases = pd.read_parquet(cases_path)
    keys = ["session_key", "driver_number", "start_lap", "horizon"]
    for frame in (own, cases):
        frame["driver_number"] = frame["driver_number"].astype(str)
    if set(cases.session_key) - set(own.session_key):
        raise ValueError("Recursive cases include sessions outside this validation set")
    matched = own.merge(cases, on=keys, how="inner", validate="one_to_one")
    if matched.empty:
        raise ValueError("No common validation origin/horizon windows")
    parity = {
        "frozen_terminal_error_s": matched.frozen_terminal_s - matched.target_terminal_lap_time_s,
        "frozen_cumulative_error_s": matched.frozen_cumulative_s - matched.target_cumulative_time_s,
        "drift_terminal_error_s": matched.drift_terminal_s - matched.target_terminal_lap_time_s,
        "drift_cumulative_error_s": matched.drift_cumulative_s - matched.target_cumulative_time_s,
    }
    for column, expected in parity.items():
        if not np.allclose(matched[column], expected, atol=1e-7, rtol=0):
            raise ValueError(f"Recursive/direct target or baseline alignment differs: {column}")
    matched["direct_terminal_error_s"] = matched.predicted_terminal_lap_time_s - matched.target_terminal_lap_time_s
    matched["direct_cumulative_error_s"] = matched.predicted_cumulative_time_s - matched.target_cumulative_time_s
    output.mkdir(parents=True, exist_ok=True)
    matched.to_parquet(output / "matched_windows.parquet", index=False)
    summary = {}
    for horizon, group in matched.groupby("horizon"):
        item = {"windows": len(group), "races": int(group.session_key.nunique()),
            "direct_terminal_mae_s": float(group.direct_terminal_error_s.abs().mean()),
            "recursive_terminal_mae_s": float(group.terminal_error_s.abs().mean()),
            "direct_cumulative_mae_s": float(group.direct_cumulative_error_s.abs().mean()),
            "recursive_cumulative_mae_s": float(group.cumulative_error_s.abs().mean()),
            "frozen_terminal_mae_s": float(group.frozen_terminal_error_s.abs().mean()),
            "frozen_cumulative_mae_s": float(group.frozen_cumulative_error_s.abs().mean()),
            "drift_terminal_mae_s": float(group.drift_terminal_error_s.abs().mean()),
            "drift_cumulative_mae_s": float(group.drift_cumulative_error_s.abs().mean()),
            "aligned_drift_terminal_mae_s": float((group.aligned_drift_terminal_s - group.target_terminal_lap_time_s).abs().mean()),
            "aligned_drift_cumulative_mae_s": float((group.aligned_drift_cumulative_s - group.target_cumulative_time_s).abs().mean())}
        for target in ("terminal", "cumulative"):
            difference = group[f"direct_{target}_error_s"].abs() - group[f"{target}_error_s"].abs()
            clustered = pd.DataFrame({"session_key": group.session_key, "difference": difference}).groupby("session_key")["difference"].agg(["sum", "count"])
            if len(clustered) >= 2:
                rng = np.random.default_rng(571 + int(horizon))
                indexes = rng.integers(len(clustered), size=(2000, len(clustered)))
                samples = clustered["sum"].to_numpy()[indexes].sum(1) / clustered["count"].to_numpy()[indexes].sum(1)
                interval = np.quantile(samples, [.025, .975]).tolist()
            else:
                interval = None
            item[f"paired_{target}_mae_difference_s"] = float(difference.mean())
            item[f"paired_{target}_race_bootstrap_ci95_s"] = interval
        summary[str(int(horizon))] = item
    report = {"dataset_sha256": metadata["dataset_sha256"], "direct_model_sha256": metadata["model_sha256"],
        "recursive_model_sha256": reference["model_sha256"],
        "recursive_recurrence_sha256": reference.get("recurrence_source_sha256"),
        "recursive_cases_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(),
        "comparison_source_sha256": _fingerprints(), "recursive_windows": len(cases),
        "matched_windows": len(matched), "unmatched_recursive_windows": len(cases) - len(matched),
        "evaluation": "matched development validation only; final test untouched", "horizons": summary,
        "uncertainty": "paired whole-race bootstrap over overlapping conditional windows; small/nonrandom race sample limits apply",
        "bootstrap": {"repetitions": 2000, "seed": "571+horizon", "negative_difference_favors": "direct"}}
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, default=160_000)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--compare-recursive", type=Path)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    if args.compare_recursive:
        if args.model_dir is None:
            parser.error("--compare-recursive requires --model-dir")
        result = compare_recursive_validation(args.model_dir, args.data, args.compare_recursive, args.output)
    else:
        result = train_direct_horizon(args.data, args.output, DirectConfig(seed=args.seed,
            max_train_rows=args.max_train_rows, extra_trees=args.trees, hgb_iterations=args.iterations))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
