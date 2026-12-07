"""Native-categorical CatBoost comparator for conditional lap-start pace.

Only train/validation races enter this experiment. The native model embeds its
experiment identity, uses validation-only early stopping, and exports a portable
point predictor without interval fields. GPU refits are not bit deterministic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import forecast
from .forecast import FEATURES, FEATURE_CATEGORICAL, CausalBaselineResidual, assign_splits, build_features, metrics
from .inference import PacePredictor


@dataclass(frozen=True)
class BoostingConfig:
    seed: int = 17
    depth: int = 6
    loss: str = "MAE"
    iterations: int = 3000
    learning_rate: float = .035
    l2_leaf_reg: float = 10.
    early_stopping_rounds: int = 150
    cpu_threads: int = 2
    device: str = "GPU"
    gpu_ram_part: float = .30

    def __post_init__(self):
        if self.device not in {"CPU", "GPU"} or self.loss not in {"MAE", "RMSE"}:
            raise ValueError("Supported device/loss: CPU/GPU and MAE/RMSE")
        if not 1 <= self.depth <= 10 or min(self.iterations, self.early_stopping_rounds, self.cpu_threads) < 1:
            raise ValueError("Invalid boosting depth/iteration/thread limits")
        if not np.isfinite([self.learning_rate, self.l2_leaf_reg, self.gpu_ram_part]).all() or not (
                0 < self.learning_rate <= 1 and self.l2_leaf_reg > 0 and 0 < self.gpu_ram_part <= 1):
            raise ValueError("Invalid boosting learning/memory scales")


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _source_identity() -> dict:
    package = Path(__file__).resolve().parent
    names = ["forecast.py", "boosting.py", "inference.py", "learned_rollout.py",
             "point_features.py", "pace_artifacts.py"]
    return {name: _sha(package / name) for name in names}


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def development_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Assign the full catalog before removing all cal/test observation rows."""
    catalog = raw[["session_key", "session_date"]].drop_duplicates()
    assignment = assign_splits(catalog, catalog)
    mapping = assignment.set_index("session_key").split.to_dict()
    selected = raw.loc[raw.session_key.map(mapping).isin(["train", "validation"])]
    features = build_features(selected)
    features["split"] = features.session_key.map(mapping)
    return features.loc[features.target_eligible].copy()


class BoostedPacePredictor(PacePredictor):
    """Point-only predictor, with the same new-race recursive API as PacePredictor."""
    @classmethod
    def from_directory(cls, model_dir: str | Path) -> "BoostedPacePredictor":
        import catboost
        from catboost import CatBoostRegressor
        directory = Path(model_dir)
        report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        if report.get("kind") != "native_catboost_pace" or report["feature_allowlist"] != FEATURES:
            raise ValueError("Native boosting model feature/kind contract mismatch")
        identity = report.get("identity")
        fields = ["dataset_sha256", "source_sha256", "config", "feature_allowlist", "versions"]
        if not isinstance(identity, dict) or any(key not in report or key not in identity
                or report[key] != identity[key] for key in fields):
            raise ValueError("Native boosting external and embedded identity fields differ")
        if report["source_sha256"] != _source_identity():
            raise ValueError("Boosting source differs; use the frozen fitted source")
        if report["versions"]["catboost"] != catboost.__version__:
            raise ValueError("CatBoost runtime differs from fitted native model version")
        path = directory / "point_model.cbm"
        if _sha(path) != report["model_sha256"]:
            raise ValueError("Native boosting artifact checksum mismatch")
        model = CatBoostRegressor()
        model.load_model(str(path))
        if model.feature_names_ != FEATURES or model.get_metadata().get("experiment_identity") != _canonical(report["identity"]):
            raise ValueError("Native boosting embedded feature/experiment identity mismatch")
        selected = report["selected_model"]
        if model.get_metadata().get("selected_model") != selected:
            raise ValueError("Native boosting embedded selection differs from metadata")
        if selected == "catboost":
            point = model
        elif selected == "median5":
            point = None
        elif selected in {"median3", "last_clean", "drift", "damped_drift"}:
            point = CausalBaselineResidual(selected)
        else:
            raise ValueError("Unknown selected native boosting/reference model")
        return cls({"point": point, "features": FEATURES}, report)

    def predict_features(self, features: pd.DataFrame) -> np.ndarray:
        point = self.bundle["point"]
        baseline = features.prior_clean_median_5.to_numpy(float)
        return baseline if point is None else baseline + point.predict(features[FEATURES])


def train_boosting(data_path: str | Path, output_dir: str | Path,
                   config: BoostingConfig | None = None, resume: bool = False) -> dict:
    import catboost
    from catboost import CatBoostRegressor
    cfg = config or BoostingConfig()
    started = time.perf_counter()
    source, output = Path(data_path), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ["metrics.json", "point_model.cbm"]):
        raise FileExistsError("A completed/native artifact already exists; use a new directory")
    protocol_path = output / "protocol.json"
    if resume and (not protocol_path.exists() or not (output / "native.cbsnapshot").exists()):
        raise FileNotFoundError("Explicit resume requires a prior protocol and native snapshot")
    if protocol_path.exists() and not resume:
        raise FileExistsError("An unfinished boosting run exists; explicitly resume it or use a new directory")
    dataset_hash, source_hashes = _sha(source), _source_identity()
    features = development_features(pd.read_parquet(source))
    training, validation = (features.loc[features.split.eq(part)].copy() for part in ["train", "validation"])
    if min(len(training), len(validation)) < 20:
        raise ValueError("At least twenty eligible train and validation observations required")
    columns = ["row_id", "session_key", "target_lap_time", *FEATURES]
    # Hash the actual fitted rows/columns, not a salted pandas object hash.
    matrix_hashes = {}
    for name, frame in [("training", training), ("validation", validation)]:
        payload = frame[columns].to_csv(index=False, float_format="%.17g", na_rep="NaN", lineterminator="\n").encode()
        matrix_hashes[name] = hashlib.sha256(payload).hexdigest()
    versions = {"catboost": catboost.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                "python": platform.python_version()}
    identity = {"dataset_sha256": dataset_hash, "source_sha256": source_hashes,
                "config": asdict(cfg), "feature_allowlist": FEATURES, "input_matrix_sha256": matrix_hashes,
                "versions": versions}
    protocol = {"identity": identity, "partition": "training fit and validation-only selection/early stopping",
        "candidates": ["catboost", "median5", "median3", "last_clean", "drift", "damped_drift"],
        "selection": "minimum validation MAE; a transparent reference may win",
        "intervals": "point only; none estimated", "gpu_reproducibility": "GPU refits are not bit deterministic",
        "gpu_documentation": "https://catboost.ai/docs/en/features/training-on-gpu",
        "snapshot_documentation": "https://catboost.ai/docs/en/references/training-parameters/output",
        "snapshot_scope": "Native interruption recovery; exact continuation is not independently guaranteed",
        "test_status": "locked; calibration/final-test targets not constructed or scored"}
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Boosting resume data/source/config/runtime/input identity changed")
        if not (output / "native.cbsnapshot").exists():
            raise FileNotFoundError("No native interrupted-run snapshot is available")
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    from .campaign import process_identity
    import os
    process = {"pid": os.getpid(), "process_creation_identity": process_identity(os.getpid()), "phase": "running"}
    (output / "run_state.json").write_text(json.dumps(process, indent=2), encoding="utf-8")
    parameters = {"iterations": cfg.iterations, "depth": cfg.depth, "learning_rate": cfg.learning_rate,
        "loss_function": cfg.loss, "eval_metric": "MAE", "l2_leaf_reg": cfg.l2_leaf_reg,
        "random_seed": cfg.seed, "thread_count": cfg.cpu_threads, "task_type": cfg.device,
        "border_count": 128, "max_ctr_complexity": 1, "counter_calc_method": "SkipTest",
        "train_dir": str((output / "native_logs").resolve()),
        "metadata": {"experiment_identity": _canonical(identity)}}
    if cfg.device == "GPU":
        parameters.update(devices="0", gpu_ram_part=cfg.gpu_ram_part)
    model = CatBoostRegressor(**parameters)
    base_train, base_val = (frame.prior_clean_median_5.to_numpy(float) for frame in [training, validation])
    model.fit(training[FEATURES], training.target_lap_time.to_numpy(float) - base_train,
        cat_features=FEATURE_CATEGORICAL,
        eval_set=(validation[FEATURES], validation.target_lap_time.to_numpy(float) - base_val),
        early_stopping_rounds=cfg.early_stopping_rounds, use_best_model=True,
        save_snapshot=True, snapshot_file=str((output / "native.cbsnapshot").resolve()),
        snapshot_interval=30, verbose=250)
    target = validation.target_lap_time.to_numpy(float)
    candidates = {"catboost": base_val + model.predict(validation[FEATURES]), "median5": base_val}
    for kind in ["median3", "last_clean", "drift", "damped_drift"]:
        candidates[kind] = base_val + CausalBaselineResidual(kind).predict(validation[FEATURES])
    scores = {name: metrics(target, point) for name, point in candidates.items()}
    selected = min(scores, key=lambda name: scores[name]["mae_s"])
    model.get_metadata()["selected_model"] = selected
    model.save_model(str(output / "point_model.cbm"))
    predictions = validation[["row_id", "session_key", "driver_number", "lap_number", "target_lap_time",
                              "prior_clean_median_5", "prior_clean_last"]].copy()
    predictions["prediction"] = candidates[selected]
    predictions["catboost_prediction"] = candidates["catboost"]
    predictions.to_parquet(output / "validation_predictions.parquet", index=False)
    (output / "learning_history.json").write_text(json.dumps(model.get_evals_result(), indent=2), encoding="utf-8")
    report = {"kind": "native_catboost_pace", "identity": identity, "source_sha256": source_hashes,
        "dataset_sha256": dataset_hash, "model_sha256": _sha(output / "point_model.cbm"),
        "feature_allowlist": FEATURES, "versions": versions, "config": asdict(cfg),
        "selected_model": selected, "validation_models": scores, "validation": scores[selected],
        "catboost_best_iteration": int(model.get_best_iteration()), "catboost_retained_trees": int(model.tree_count_),
        "fitted_parameters": model.get_all_params(),
        "predictions_sha256": _sha(output / "validation_predictions.parquet"),
        "splits": {name: {"rows": len(frame), "sessions": sorted(int(key) for key in frame.session_key.unique())}
                   for name, frame in [("train", training), ("validation", validation)]},
        "test_status": protocol["test_status"], "intervals": "point-only model; no interval guarantee",
        "estimand": "conditional clean dry green non-pit pace at lap start; corrected archival observations",
        "limitations": ["Post-selection validation evidence", "No causal pit counterfactual interpretation",
                        "GPU refits are nondeterministic; native snapshots do not establish exact replay"],
        "elapsed_seconds": time.perf_counter() - started}
    if _sha(source) != dataset_hash or _source_identity() != source_hashes:
        raise ValueError("Boosting source/data changed during fitting")
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    reloaded = BoostedPacePredictor.from_directory(output)
    max_error = float(np.max(np.abs(reloaded.predict_features(validation) - predictions.prediction.to_numpy())))
    if max_error > 1e-8:
        raise ValueError("Native boosting reload predictions differ")
    (output / "reload_verification.json").write_text(json.dumps({"max_abs_s": max_error,
        "validation_rows": len(validation), "native_embedding_matches": True}, indent=2), encoding="utf-8")
    process.update(phase="terminal", model_sha256=report["model_sha256"])
    (output / "run_state.json").write_text(json.dumps(process, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--loss", choices=["MAE", "RMSE"], default="MAE")
    parser.add_argument("--device", choices=["CPU", "GPU"], default="GPU")
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    report = train_boosting(args.data, args.output, BoostingConfig(seed=args.seed, depth=args.depth,
        loss=args.loss, device=args.device, iterations=args.iterations), resume=args.resume)
    print(json.dumps({"selected_model": report["selected_model"], "validation": report["validation"],
                      "best_iteration": report["catboost_best_iteration"], "elapsed_seconds": report["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
