"""Portable validation-selected point blend with separate tree intervals.

No member is retrained. Embedded CPU models and processors require no original
training directories. Calibration and final-test quantities never select weights.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from . import forecast, neural
from .forecast import FEATURES, assign_splits, build_features, metrics, predict_bundle
from .neural import NeuralConfig, PaceNet

DEFAULT_TREE_WEIGHTS = (0., .25, .5, .75, 1.)


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dependencies() -> dict[str, str]:
    return {"ensemble.py": _sha(__file__), "neural.py": _sha(neural.__file__)}


def verify_dependency_sources(metadata: dict) -> None:
    for filename, expected in metadata.get("dependency_source_sha256", {}).items():
        if Path(filename).name != filename or filename not in {"ensemble.py", "neural.py"}:
            raise ValueError("Unsupported ensemble dependency source")
        if _sha(Path(__file__).with_name(filename)) != expected:
            raise ValueError(f"Ensemble dependency source differs: {filename}")


def _serial_forest(estimator):
    model = getattr(estimator, "named_steps", {}).get("model")
    if model is not None and hasattr(model, "n_jobs"):
        model.n_jobs = 1
    return estimator


class FrozenNeuralResidual:
    """A fitted preprocessing/model pair, entirely embedded on CPU."""
    def __init__(self, processor, model: PaceNet):
        self.processor = processor
        self.model = model.to("cpu").eval()

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = self.processor.transform(frame[FEATURES]).astype(np.float32)
        with torch.inference_mode():
            result = self.model(torch.from_numpy(matrix)).numpy()
        if not np.isfinite(result).all():
            raise ValueError("Neural residual forecast is not finite")
        return result


class WeightedResidualEnsemble:
    """Blend residual seconds; the shared median baseline is added once."""
    def __init__(self, tree, neural_residual: FrozenNeuralResidual, tree_weight: float):
        if not np.isfinite(tree_weight) or not 0 <= tree_weight <= 1:
            raise ValueError("Tree weight must be finite and in [0,1]")
        self.tree = _serial_forest(tree)
        self.neural = neural_residual
        self.tree_weight = float(tree_weight)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        tree = np.zeros(len(frame)) if self.tree is None else self.tree.predict(frame[FEATURES])
        return self.tree_weight * tree + (1. - self.tree_weight) * self.neural.predict(frame)


def _verify_saved_prediction(frame: pd.DataFrame, point: np.ndarray, saved: pd.DataFrame, label: str) -> float:
    if saved.row_id.duplicated().any():
        raise ValueError(f"Duplicate saved {label} validation identities")
    compared = frame[["row_id", "target_lap_time", "prior_clean_median_5"]].assign(reloaded=point).merge(
        saved[["row_id", "target_lap_time", "prior_clean_median_5", "prediction"]],
        on="row_id", how="outer", suffixes=("", "_saved"), validate="one_to_one", indicator=True)
    if not compared._merge.eq("both").all() or not np.allclose(compared.target_lap_time,
            compared.target_lap_time_saved, atol=1e-8, rtol=0) or not np.allclose(
            compared.prior_clean_median_5, compared.prior_clean_median_5_saved, atol=1e-8, rtol=0):
        raise ValueError(f"Saved {label} validation rows/targets/baselines differ")
    error = float(np.max(np.abs(compared.reloaded - compared.prediction)))
    if error > 1e-6:
        raise ValueError(f"Reloaded {label} predictions differ from member: {error}")
    return error


def _load_members(tree_dir: Path, neural_dir: Path, dataset_hash: str):
    tree_report = json.loads((tree_dir / "metrics.json").read_text(encoding="utf-8"))
    neural_report = json.loads((neural_dir / "metrics.json").read_text(encoding="utf-8"))
    identity = neural_report["identity"]
    source_hash = _sha(forecast.__file__)
    if any(report["dataset_sha256"] != dataset_hash for report in (tree_report, neural_report)) or identity["dataset_sha256"] != dataset_hash:
        raise ValueError("Ensemble members and requested dataset differ")
    if any("test_status" in report and not report["test_status"].startswith("locked")
           for report in (tree_report, neural_report)):
        raise ValueError("Choose locked development members before final-test evaluation")
    if tree_report["forecast_source_sha256"] != source_hash or identity["source_sha256"] != {
            "forecast.py": source_hash, "neural.py": _sha(neural.__file__)}:
        raise ValueError("Member source implementations differ from packaging source")
    if tree_report["feature_allowlist"] != FEATURES or identity["features"] != FEATURES:
        raise ValueError("Member feature contracts differ")
    tree_path, neural_path = tree_dir / "pace_bundle.joblib", neural_dir / "pace_net.pt"
    if _sha(tree_path) != tree_report["model_sha256"] or _sha(neural_path) != neural_report["model_sha256"]:
        raise ValueError("Member model artifact checksum mismatch")
    processor_path = neural_dir / "preprocessor.joblib"
    if _sha(processor_path) != identity["preprocessor_sha256"]:
        raise ValueError("Neural preprocessor checksum mismatch")
    tree_bundle = joblib.load(tree_path)
    if tree_bundle["features"] != FEATURES:
        raise ValueError("Tree bundle feature contract differs")
    saved = torch.load(neural_path, map_location="cpu", weights_only=False)
    if (saved["identity"] != identity or saved["dataset_sha256"] != dataset_hash
            or saved["features"] != FEATURES or saved["config"] != neural_report["config"]):
        raise ValueError("Neural embedded checkpoint identity differs")
    model = PaceNet(saved["input_dim"], NeuralConfig(**saved["config"]))
    model.load_state_dict(saved["state_dict"])
    member = FrozenNeuralResidual(joblib.load(processor_path), model)
    provenance = {"tree": {"run_name": tree_dir.name, "metrics_sha256": _sha(tree_dir / "metrics.json"),
        "model_sha256": tree_report["model_sha256"], "source_sha256": {"forecast.py": source_hash}},
        "neural": {"run_name": neural_dir.name, "metrics_sha256": _sha(neural_dir / "metrics.json"),
        "model_sha256": neural_report["model_sha256"], "preprocessor_sha256": _sha(processor_path),
        "source_sha256": identity["source_sha256"]}}
    for name, report in (("tree", tree_report), ("neural", neural_report)):
        provenance[name]["test_status"] = report.get("test_status", "not supplied by synthetic fixture")
    return tree_bundle, member, tree_report, provenance


def package_ensemble(data_path: str | Path, tree_dir: str | Path, neural_dir: str | Path,
                     output_dir: str | Path, weights=DEFAULT_TREE_WEIGHTS,
                     reference_grid: str | Path | None = None, score_calibration: bool = True) -> dict:
    """Select a fixed blend on validation, preserving the tree interval provider."""
    data_path, tree_dir, neural_dir, output = map(Path, (data_path, tree_dir, neural_dir, output_dir))
    if any((output / filename).exists() for filename in ("metrics.json", "pace_bundle.joblib")):
        raise FileExistsError("Ensemble destination already contains a fitted artifact")
    weights = tuple(float(w) for w in weights)
    if not weights or len(set(weights)) != len(weights) or not np.isfinite(weights).all() or not all(0 <= w <= 1 for w in weights):
        raise ValueError("Distinct finite blend weights must lie in [0,1]")
    dataset_hash, dependencies = _sha(data_path), _dependencies()
    tree_bundle, neural_member, tree_report, provenance = _load_members(tree_dir, neural_dir, dataset_hash)
    raw = pd.read_parquet(data_path)
    # Fixed full raw catalog determines partitions before eligibility filtering.
    features = assign_splits(build_features(raw), raw)
    validation = features.loc[features.split.eq("validation") & features.target_eligible].copy()
    if validation.empty:
        raise ValueError("No eligible validation rows")
    tree_point = predict_bundle(tree_bundle, validation)[0]
    neural_point = validation.prior_clean_median_5.to_numpy(float) + neural_member.predict(validation)
    tree_saved = pd.read_parquet(tree_dir / "predictions.parquet")
    if "split" in tree_saved:
        tree_saved = tree_saved.loc[tree_saved.split.eq("validation")]
    neural_saved = pd.read_parquet(neural_dir / "validation_predictions.parquet")
    replay_errors = {"tree_max_abs_s": _verify_saved_prediction(validation, tree_point, tree_saved, "tree"),
                     "neural_cpu_max_abs_s": _verify_saved_prediction(validation, neural_point, neural_saved, "neural")}
    provenance["tree"]["prediction_artifact_sha256"] = _sha(tree_dir / "predictions.parquet")
    provenance["neural"]["prediction_artifact_sha256"] = _sha(neural_dir / "validation_predictions.parquet")
    target = validation.target_lap_time.to_numpy(float)
    grid = [{"tree_weight": w, **metrics(target, w * tree_point + (1-w) * neural_point)} for w in weights]
    selected = min(grid, key=lambda row: row["mae_s"])["tree_weight"]
    if reference_grid is not None:
        reference = json.loads(Path(reference_grid).read_text(encoding="utf-8"))
        if reference["dataset_sha256"] != dataset_hash or reference["validation_laps"] != len(validation):
            raise ValueError("Reference grid data/cohort differs")
        if ("tree" in reference and Path(reference["tree"]).name != tree_dir.name) or \
                ("neural" in reference and Path(reference["neural"]).name != neural_dir.name):
            raise ValueError("Reference grid member identities differ")
        expected = {row["tree_weight"]: row["mae_s"] for row in reference["grid"]}
        if set(expected) != set(weights) or any(abs(row["mae_s"] - expected[row["tree_weight"]]) > 1e-6 for row in grid) \
                or selected != reference["selected_tree_weight"]:
            raise ValueError("Reloaded validation grid differs from predeclared reference")
        provenance["reference_grid_sha256"] = _sha(reference_grid)
    bundle = copy.deepcopy(tree_bundle)
    bundle.update({"point": WeightedResidualEnsemble(copy.deepcopy(tree_bundle["point"]), neural_member, selected),
        "selected_model": "fixed_weight_tree_neural_ensemble", "ensemble_tree_weight": selected,
        "dependency_source_sha256": dependencies,
        "interval_provider": "unaltered tree quantile models and tree calibration correction"})
    output.mkdir(parents=True, exist_ok=True)
    prediction_tables = []
    report = {"kind": "portable_point_ensemble", "dataset_sha256": dataset_hash,
        "forecast_source_sha256": _sha(forecast.__file__), "dependency_source_sha256": dependencies,
        "feature_allowlist": FEATURES, "estimand": tree_bundle["estimand"],
        "selected_model": bundle["selected_model"], "ensemble_tree_weight": selected,
        "best_baseline_name": tree_bundle["best_baseline_name"], "splits": copy.deepcopy(tree_report["splits"]),
        "validation_models": {f"tree_weight_{row['tree_weight']:g}": {k: v for k, v in row.items() if k != "tree_weight"} for row in grid},
        "selection_criterion": "minimum validation MAE over declared fixed weights; member selection also used validation",
        "member_provenance": provenance, "member_replay_errors": replay_errors,
        "interval_method": "Unaltered tree quantile providers and held-out correction, independent of blended point prediction",
        "conformal_correction_s": tree_bundle["conformal_correction_s"],
        "validation_interval_scope": tree_report.get("validation_interval_scope", "retrospective post-calibration diagnostic"),
        "test_status": "locked; not evaluated", "limitations": [
            "Validation selected members and weight; reported validation gains are post-selection development evidence.",
            "Intervals come only from the tree provider; neural disagreement is not an uncertainty estimate.",
            "Clean-lap retrospective continuation does not identify counterfactual pit effects.",
            "Temporal shifts and corrected archival data limit prospective performance and coverage claims."]}
    for partition in ["validation"] + (["calibration"] if score_calibration else []):
        frame = features.loc[features.split.eq(partition) & features.target_eligible].copy()
        if frame.empty:
            continue
        point, lower, upper = predict_bundle(bundle, frame)
        _, tree_lower, tree_upper = predict_bundle(tree_bundle, frame)
        if not np.array_equal(lower, tree_lower) or not np.array_equal(upper, tree_upper):
            raise AssertionError("Ensemble changed tree interval providers")
        y = frame.target_lap_time.to_numpy(float)
        base = frame.prior_clean_median_5.to_numpy(float)
        baseline = bundle.get("best_baseline")
        baseline_point = base if baseline is None else base + baseline.predict(frame[FEATURES])
        report[partition] = {**metrics(y, point), "interval_coverage": float(np.mean((y >= lower) & (y <= upper))),
            "mean_interval_width_s": float(np.mean(upper-lower)), "baseline": metrics(y, base),
            "best_baseline": {"name": bundle["best_baseline_name"], **metrics(y, baseline_point)}}
        saved = frame[["row_id", "session_key", "session_date", "driver_number", "lap_number", "split", "target_lap_time", "prior_clean_median_5"]].copy()
        saved["prediction"], saved["lower_90"], saved["upper_90"] = point, lower, upper
        saved["best_baseline_prediction"] = baseline_point
        prediction_tables.append(saved)
    joblib.dump(bundle, output / "pace_bundle.joblib", compress=3)
    pd.concat(prediction_tables).to_parquet(output / "predictions.parquet", index=False)
    report["model_sha256"] = _sha(output / "pace_bundle.joblib")
    report["predictions_sha256"] = _sha(output / "predictions.parquet")
    (output / "blend_grid.json").write_text(json.dumps(grid, indent=2), encoding="utf-8")
    (output / "member_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    package_path = Path(__file__).parent
    source_manifest = {}
    for source in package_path.glob("*.py"):
        destination = output / "source/pitwall_bench" / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        source_manifest[source.name] = _sha(destination)
    (output / "source_manifest.json").write_text(json.dumps(source_manifest, indent=2), encoding="utf-8")
    if _dependencies() != dependencies or _sha(data_path) != dataset_hash:
        raise ValueError("Ensemble source/data changed during packaging")
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def load_ensemble(directory: str | Path, data_path: str | Path | None = None) -> dict:
    directory = Path(directory)
    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    if _sha(directory / "pace_bundle.joblib") != report["model_sha256"]:
        raise ValueError("Ensemble model checksum mismatch")
    if _sha(forecast.__file__) != report["forecast_source_sha256"]:
        raise ValueError("Ensemble forecast source differs")
    verify_dependency_sources(report)
    if data_path is not None and _sha(data_path) != report["dataset_sha256"]:
        raise ValueError("Ensemble dataset checksum mismatch")
    bundle = joblib.load(directory / "pace_bundle.joblib")
    if bundle["features"] != FEATURES or bundle.get("dependency_source_sha256") != report["dependency_source_sha256"]:
        raise ValueError("Ensemble embedded feature/source contract differs")
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--neural", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-grid", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(package_ensemble(args.data, args.tree, args.neural, args.output,
                                     reference_grid=args.reference_grid), indent=2))


if __name__ == "__main__":
    # Keep estimator pickle paths canonical when invoked with python -m.
    from pitwall_bench.ensemble import main as canonical_main
    canonical_main()
