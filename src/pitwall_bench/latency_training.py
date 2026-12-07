"""Training-only publication-delay augmentation for one-step point forecasts.

Each original training lap has total weight one across its supported variants.
Validation uses a fixed intersection of targets at all declared delays. This
module provides point forecasts only; no interval provider or test scorer exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from . import analysis, feed_stress, forecast
from .forecast import FEATURES, CausalBaselineResidual, assign_splits, make_preprocessor, metrics

ARTIFACT_TYPE = "latency_augmented_point_v1"


@dataclass(frozen=True)
class LatencyTrainingConfig:
    seed: int = 17
    delays: tuple[float, ...] = (0., 2., 30., 120.)
    cpu_threads: int = 2
    extra_trees: int = 250
    hgb_iterations: int = 300

    def __post_init__(self):
        if not self.delays or self.delays[0] != 0 or len(set(self.delays)) != len(self.delays):
            raise ValueError("Distinct delays must begin with zero")
        if not np.isfinite(self.delays).all() or min(self.delays) < 0:
            raise ValueError("Delays must be finite and nonnegative")
        if not 1 <= self.cpu_threads <= 2 or min(self.extra_trees, self.hgb_iterations) < 1:
            raise ValueError("Use one/two CPU threads and positive estimator counts")


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fingerprints() -> dict[str, str]:
    return {"latency_training.py": _sha(__file__), "forecast.py": _sha(forecast.__file__),
            "feed_stress.py": _sha(feed_stress.__file__), "analysis.py": _sha(analysis.__file__)}


def build_latency_examples(raw: pd.DataFrame, partition: str,
                           config: LatencyTrainingConfig | None = None) -> pd.DataFrame:
    """Build only train or validation histories after freezing the raw catalog."""
    cfg = config or LatencyTrainingConfig()
    if partition not in {"train", "validation"}:
        raise ValueError("Only train/validation examples are permitted")
    catalog = raw[["session_key", "session_date"]].drop_duplicates()
    assigned = assign_splits(catalog, catalog)
    keys = assigned.loc[assigned.split.eq(partition), "session_key"]
    source = raw.loc[raw.session_key.isin(keys)].copy()
    tables = []
    for delay in cfg.delays:
        frame = forecast.build_features(feed_stress.delay_lap_publication(source, delay))
        frame = frame.loc[frame.target_eligible].copy()
        if frame.empty:
            raise ValueError(f"No supported {partition} examples at delay {delay}")
        frame["additional_lap_delay_s"] = float(delay)
        frame["split"] = partition
        tables.append(frame)
    examples = pd.concat(tables, ignore_index=True)
    if examples.duplicated(["row_id", "additional_lap_delay_s"]).any():
        raise ValueError("Duplicate original-lap/delay identity")
    if examples.groupby("row_id").target_lap_time.nunique().gt(1).any():
        raise ValueError("Target changed across delay variants")
    counts = examples.groupby("row_id").size()
    examples["original_lap_weight"] = examples.row_id.map(counts).rdiv(1.)
    examples["common_across_delays"] = examples.row_id.isin(counts.index[counts.eq(len(cfg.delays))])
    if not examples.groupby("row_id").original_lap_weight.sum().sub(1.).abs().lt(1e-12).all():
        raise ValueError("Each original training lap must have total variant weight one")
    return examples


def _point(estimator, frame: pd.DataFrame) -> np.ndarray:
    base = frame.prior_clean_median_5.to_numpy(float)
    point = base if estimator is None else base + estimator.predict(frame[FEATURES])
    if not np.isfinite(point).all() or np.any(point <= 0):
        raise ValueError("Point forecast must be finite and positive")
    return point


def _scores(frame: pd.DataFrame, point: np.ndarray) -> dict:
    result = {}
    for delay in sorted(frame.additional_lap_delay_s.unique()):
        mask = frame.additional_lap_delay_s.eq(delay).to_numpy()
        part = frame.loc[mask]
        result[str(float(delay))] = {**metrics(part.target_lap_time.to_numpy(float), point[mask]),
            "races": int(part.session_key.nunique()), "original_laps": int(part.row_id.nunique())}
    return result


def fit_latency_forecaster(data_path: str | Path, output_dir: str | Path,
                           config: LatencyTrainingConfig | None = None) -> dict:
    cfg, started = config or LatencyTrainingConfig(), time.monotonic()
    source, output = Path(data_path), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ["protocol.json", "metrics.json", "point_bundle.joblib"]):
        raise FileExistsError("Use a new latency training output directory")
    dataset_hash, fingerprints = _sha(source), _fingerprints()
    protocol = {"artifact_type": ARTIFACT_TYPE, "config": asdict(cfg), "dataset_sha256": dataset_hash,
        "source_sha256": fingerprints, "features": FEATURES,
        "selection": "minimum equal-delay mean validation MAE on exact common-supported original targets",
        "candidates": ["median5", "median3", "last_clean", "drift", "damped_drift", "extra_trees", "hist_gradient_boosting"],
        "training_weights": "each original lap has total weight one across its available delay variants",
        "heldout_policy": "Only train/validation raw sessions enter feature construction; calibration/test not scored",
        "channels": "Only lap-result publication is delayed; current weather/gaps/tyre status unchanged",
        "intervals": "none; point-only artifact"}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    source_manifest = {}
    for path in Path(__file__).parent.glob("*.py"):
        destination = output / "source/pitwall_bench" / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        source_manifest[path.name] = _sha(destination)
    (output / "source_manifest.json").write_text(json.dumps(source_manifest, indent=2), encoding="utf-8")
    raw = pd.read_parquet(source)
    train = build_latency_examples(raw, "train", cfg)
    validation = build_latency_examples(raw, "validation", cfg)
    common = validation.loc[validation.common_across_delays].copy()
    if min(len(train), len(common)) < 20 or set(train.session_key) & set(validation.session_key):
        raise ValueError("Insufficient or overlapping train/validation examples")
    train.to_parquet(output / "training_examples.parquet", index=False)
    validation.to_parquet(output / "validation_examples.parquet", index=False)
    train[["row_id", "additional_lap_delay_s", "original_lap_weight"]].to_csv(output / "training_weights.csv", index=False)
    models = {"median5": None, **{kind: CausalBaselineResidual(kind) for kind in ["median3", "last_clean", "drift", "damped_drift"]}}
    candidates = {
        "extra_trees": Pipeline([("features", make_preprocessor()), ("model", ExtraTreesRegressor(
            n_estimators=cfg.extra_trees, max_depth=15, min_samples_leaf=8, max_features=.85,
            n_jobs=cfg.cpu_threads, random_state=cfg.seed))]),
        "hist_gradient_boosting": Pipeline([("features", make_preprocessor()), ("model", HistGradientBoostingRegressor(
            max_iter=cfg.hgb_iterations, max_leaf_nodes=11, learning_rate=.08, l2_regularization=10.,
            min_samples_leaf=35, early_stopping=False, random_state=cfg.seed))])}
    y = train.target_lap_time.to_numpy(float)-train.prior_clean_median_5.to_numpy(float)
    with threadpool_limits(limits=cfg.cpu_threads):
        for name, model in candidates.items():
            before = time.monotonic()
            model.fit(train[FEATURES], y, model__sample_weight=train.original_lap_weight.to_numpy(float))
            models[name] = model
            print(json.dumps({"event": "latency_fit", "model": name, "variants": len(train),
                "original_laps": int(train.row_id.nunique()), "seconds": time.monotonic()-before}), flush=True)
        scores, per_delay = {}, {}
        for name, model in models.items():
            scored = _scores(common, _point(model, common))
            per_delay[name] = scored
            scores[name] = float(np.mean([item["mae_s"] for item in scored.values()]))
    selected = min(scores, key=scores.get)
    for estimator in models.values():
        model = getattr(estimator, "named_steps", {}).get("model")
        if model is not None and hasattr(model, "n_jobs"):
            model.n_jobs = 1
    point = _point(models[selected], validation)
    saved = validation[["row_id", "session_key", "session_date", "driver_number", "lap_number", "split",
        "target_lap_time", "prior_clean_median_5", "prior_clean_last", "additional_lap_delay_s", "common_across_delays"]].copy()
    saved["prediction"] = point
    saved.to_parquet(output / "validation_predictions.parquet", index=False)
    bundle = {"artifact_type": ARTIFACT_TYPE, "features": FEATURES, "point": models[selected],
        "selected_model": selected, "dataset_sha256": dataset_hash, "source_sha256": fingerprints,
        "delays": list(cfg.delays), "estimand": "one-step clean dry green racing pace at lap start, with causal received histories"}
    joblib.dump(bundle, output / "point_bundle.joblib", compress=3)
    joblib.dump(models, output / "candidate_models.joblib", compress=3)
    common_saved = saved.loc[saved.common_across_delays]
    comparisons = {}
    for delay, part in common_saved.groupby("additional_lap_delay_s"):
        if part.session_key.nunique() >= 2:
            comparisons[str(float(delay))] = analysis.paired_race_bootstrap(part.assign(prior_clean_median_5=part.prior_clean_last), repetitions=2000)
    report = {**protocol, "selected_model": selected, "validation_scores": scores,
        "candidate_common_per_delay": per_delay,
        "selected_all_supported_per_delay": _scores(validation, point),
        "selected_common_per_delay": _scores(common, _point(models[selected], common)),
        "selected_minus_last_clean_common": comparisons,
        "training_original_laps": int(train.row_id.nunique()), "training_variants": len(train),
        "training_weight_sum": float(train.original_lap_weight.sum()),
        "validation_common_original_laps": int(common.row_id.nunique()),
        "training_sessions": sorted(int(s) for s in train.session_key.unique()),
        "validation_sessions": sorted(int(s) for s in validation.session_key.unique()),
        "model_sha256": _sha(output / "point_bundle.joblib"), "candidate_models_sha256": _sha(output / "candidate_models.joblib"),
        "training_examples_sha256": _sha(output / "training_examples.parquet"),
        "training_weights_sha256": _sha(output / "training_weights.csv"),
        "validation_examples_sha256": _sha(output / "validation_examples.parquet"),
        "validation_predictions_sha256": _sha(output / "validation_predictions.parquet"),
        "test_status": "locked; calibration and final-test predictions absent",
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "limitations": ["Partial-channel archive publication-delay augmentation, not measured full live-feed delay.",
            "Validation selects candidate; bootstrap intervals are descriptive after selection.",
            "Target eligibility is retrospectively clean; support requires three received clean laps.",
            "Point-only predictions: no calibrated interval or pit counterfactual claim."],
        "elapsed_seconds": time.monotonic()-started}
    if _fingerprints() != fingerprints or _sha(source) != dataset_hash:
        raise ValueError("Latency training source/data changed during fitting")
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


class LatencyPointPredictor:
    def __init__(self, bundle):
        self.bundle = bundle

    @classmethod
    def load(cls, directory: str | Path, data_path: str | Path | None = None):
        path = Path(directory)
        report = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        if report["source_sha256"] != _fingerprints():
            raise ValueError("Latency point source identity changed; use the fitted frozen source")
        if _sha(path / "point_bundle.joblib") != report["model_sha256"]:
            raise ValueError("Latency point model checksum mismatch")
        if data_path is not None and _sha(data_path) != report["dataset_sha256"]:
            raise ValueError("Latency training dataset checksum mismatch")
        bundle = joblib.load(path / "point_bundle.joblib")
        if (bundle.get("artifact_type") != ARTIFACT_TYPE or bundle.get("features") != FEATURES
                or bundle.get("source_sha256") != report["source_sha256"]
                or bundle.get("dataset_sha256") != report["dataset_sha256"]):
            raise ValueError("Latency embedded artifact contract mismatch")
        return cls(bundle)

    def predict_features(self, features: pd.DataFrame) -> np.ndarray:
        return _point(self.bundle["point"], features)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    report = fit_latency_forecaster(args.data, args.output, LatencyTrainingConfig(seed=args.seed))
    print(json.dumps({"selected_model": report["selected_model"], "validation_scores": report["validation_scores"],
        "common_validation_laps": report["validation_common_original_laps"], "elapsed_seconds": report["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
