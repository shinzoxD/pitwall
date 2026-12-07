"""Fixed-recipe V3 direct-continuation refit; no model/head reselection.

Both heads use the previously selected ExtraTrees recipe. Canonical builders,
quota sampling, preprocessing, prediction and scoring remain unchanged in
direct_horizon.py. Validation is descriptive after fitting both fixed heads.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from . import direct_horizon as direct
from .forecast import assign_splits

FIXED_FITTER_VERSION = "fixed_direct_extra_trees_v3_v1"
DATASET_SHA256 = "5ff6b431afc58b6fb14c483a3cc5c9970cbf18a102caa8261327288ef19f8955"
SELECTED = {"terminal": "extra_trees", "average": "extra_trees"}
SOURCE_NAMES = ("forecast.py", "direct_horizon.py", "fixed_direct.py")
SNAPSHOT_NAMES = ("__init__.py", *SOURCE_NAMES)
INPUTS = ("examples.parquet", "training_selection.csv", "prior_v2_recipe.json")
PROTOCOL_FIELDS = {
    "fixed_fitter_version",
    "method_version",
    "created_utc",
    "dataset_path",
    "dataset_sha256",
    "config",
    "mechanics_only",
    "selected",
    "source_sha256",
    "snapshot_sha256",
    "versions",
    "input_sha256",
    "coverage",
    "selection",
    "sampling",
    "training_rows_available",
    "training_rows_used",
    "validation_rows",
    "preparation_seconds",
    "test_status",
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _write(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
    )


def source_fingerprints():
    package = Path(__file__).resolve().parent
    return {name: _sha(package / name) for name in SOURCE_NAMES}


def _versions():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
    }


def _self_process_identity():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.GetProcessTimes.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
        )
        creation, end, cpu, user = (wintypes.FILETIME() for _ in range(4))
        if not kernel.GetProcessTimes(
            kernel.GetCurrentProcess(),
            ctypes.byref(creation),
            ctypes.byref(end),
            ctypes.byref(cpu),
            ctypes.byref(user),
        ):
            raise OSError(ctypes.get_last_error(), "Cannot identify fitter process")
        return str((creation.dwHighDateTime << 32) | creation.dwLowDateTime)
    stat = Path("/proc/self/stat")
    return (
        stat.read_text().rsplit(")", 1)[1].split()[19]
        if stat.exists()
        else str(os.getpid())
    )


def development_examples(data_path, horizons):
    """Read real TRAIN/validation rows only; retain other catalog metadata."""
    metadata = pd.read_parquet(data_path, columns=["session_key", "session_date"])
    catalog = metadata.drop_duplicates()
    assignment = assign_splits(catalog, catalog)
    keys = assignment.loc[
        assignment.split.isin(["train", "validation"]), "session_key"
    ].tolist()
    rows = pd.read_parquet(data_path, filters=[("session_key", "in", keys)])
    # The unchanged builder needs the full catalog before assigning splits.
    # Metadata envelopes contain no heldout durations or observations and are
    # removed by that builder before causal features/labels are constructed.
    envelopes = assignment.loc[
        ~assignment.session_key.isin(keys), ["session_key", "session_date"]
    ].copy()
    for name, value in dict(
        driver_number=0,
        lap_number=0,
        lap_duration=np.nan,
        compound="UNKNOWN",
        tyre_age=0,
        stint_number=0,
        date_start=pd.NaT,
    ).items():
        envelopes[name] = value
    # Unused envelopes must not upcast actual development integer/bool fields.
    for name in rows:
        if name not in envelopes and pd.api.types.is_integer_dtype(rows[name].dtype):
            envelopes[name] = 0
        elif name not in envelopes and pd.api.types.is_bool_dtype(rows[name].dtype):
            envelopes[name] = False
    examples, coverage = direct.build_horizon_examples(
        pd.concat([rows, envelopes], ignore_index=True), horizons
    )
    if not examples.split.isin(["train", "validation"]).all():
        raise ValueError("A direct continuation example escaped development partitions")
    return examples, coverage


def _config(values):
    return direct.DirectConfig(**{**values, "horizons": tuple(values["horizons"])})


def _validate_config(cfg, mechanics_only):
    if type(mechanics_only) is not bool or cfg.cpu_threads > 2:
        raise ValueError("Explicit mode and at most two CPU threads required")
    if not mechanics_only and _json(asdict(cfg)) != _json(
        asdict(direct.DirectConfig())
    ):
        raise ValueError(
            "Production fixed refit must use the exact prior seed42 recipe"
        )


def freeze_fixed_direct(
    data_path, output_dir, prior_recipe, config=None, *, mechanics_only=False
):
    cfg = config or direct.DirectConfig()
    _validate_config(cfg, mechanics_only)
    data, prior, out = (
        Path(data_path).resolve(),
        Path(prior_recipe).resolve(),
        Path(output_dir).resolve(),
    )
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Preserve the existing fixed-direct protocol")
    out.mkdir(parents=True, exist_ok=True)
    data_hash, sources, versions = _sha(data), source_fingerprints(), _versions()
    if not mechanics_only and data_hash != DATASET_SHA256:
        raise ValueError(
            "Production fixed refit requires the released quality-v3 dataset"
        )
    prior_document = json.loads(prior.read_text())
    if (
        prior_document.get("method_version") != direct.METHOD_VERSION
        or prior_document.get("selected") != SELECTED
        or _json(prior_document.get("config")) != _json(asdict(direct.DirectConfig()))
    ):
        raise ValueError(
            "Prior recipe must prove the original seed42 fixed ET selection for both heads"
        )
    before = time.perf_counter()
    with threadpool_limits(limits=cfg.cpu_threads):
        examples, coverage = development_examples(data, cfg.horizons)
        training = direct._sample_training(
            examples.loc[examples.split.eq("train")], cfg.max_train_rows, cfg.seed
        )
    validation = examples.loc[examples.split.eq("validation")]
    if min(len(training), len(validation)) < 20:
        raise ValueError("Insufficient training/validation continuation windows")
    examples.to_parquet(out / "examples.parquet", index=False)
    training[["origin_row_id", "session_key", "start_lap", "horizon"]].to_csv(
        out / "training_selection.csv", index=False
    )
    shutil.copy2(prior, out / "prior_v2_recipe.json")
    frozen = out / "source/pitwall_bench"
    frozen.mkdir(parents=True)
    package = Path(__file__).resolve().parent
    snapshot = {name: _sha(package / name) for name in SNAPSHOT_NAMES}
    for name in SNAPSHOT_NAMES:
        shutil.copy2(package / name, frozen / name)
    if (
        sources != source_fingerprints()
        or _sha(data) != data_hash
        or any(_sha(frozen / name) != digest for name, digest in snapshot.items())
    ):
        raise ValueError("Data/source changed while preparing fixed refit")
    protocol = {
        "fixed_fitter_version": FIXED_FITTER_VERSION,
        "method_version": direct.METHOD_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(data),
        "dataset_sha256": data_hash,
        "config": asdict(cfg),
        "mechanics_only": mechanics_only,
        "selected": SELECTED,
        "source_sha256": sources,
        "snapshot_sha256": snapshot,
        "versions": versions,
        "input_sha256": {name: _sha(out / name) for name in INPUTS},
        "coverage": coverage,
        "selection": "Fixed original V2 recipe: extra_trees for terminal and average. Validation scores do not select or replace either head.",
        "sampling": "unchanged canonical event/horizon quota cap and equal-horizon training weights",
        "training_rows_available": int(examples.split.eq("train").sum()),
        "training_rows_used": len(training),
        "validation_rows": len(validation),
        "preparation_seconds": time.perf_counter() - before,
        "test_status": "locked; no calibration/final-test labels constructed or used",
    }
    _write(out / "protocol.json", protocol)
    (out / "protocol.sha256").write_text(_sha(out / "protocol.json") + "\n")
    return protocol


def verify_protocol(path, expected, *, allow_mechanics=False):
    path = Path(path)
    payload = path.read_bytes()
    if len(expected) != 64 or hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Fixed-direct protocol checksum changed")
    protocol = json.loads(payload)
    if set(protocol) != PROTOCOL_FIELDS or set(protocol.get("config", {})) != set(
        direct.DirectConfig.__dataclass_fields__
    ):
        raise ValueError("Exact fixed-direct protocol/config schema required")
    if (path.parent / "protocol.sha256").read_text().strip() != expected:
        raise ValueError("Protocol sidecar differs from external digest")
    cfg = _config(protocol["config"])
    if protocol["mechanics_only"] and not allow_mechanics:
        raise ValueError("Mechanics refit requires explicit trusted opt-in")
    _validate_config(cfg, protocol["mechanics_only"])
    if (
        protocol["fixed_fitter_version"] != FIXED_FITTER_VERSION
        or protocol["method_version"] != direct.METHOD_VERSION
        or protocol["selected"] != SELECTED
        or set(protocol["input_sha256"]) != set(INPUTS)
        or set(protocol["source_sha256"]) != set(SOURCE_NAMES)
        or set(protocol["snapshot_sha256"]) != set(SNAPSHOT_NAMES)
    ):
        raise ValueError("Fixed recipe/source/input contract changed")
    if not protocol["mechanics_only"] and protocol["dataset_sha256"] != DATASET_SHA256:
        raise ValueError("Production data identity changed")
    if (
        source_fingerprints() != protocol["source_sha256"]
        or _versions() != protocol["versions"]
    ):
        raise ValueError("Fixed fitter source/runtime changed")
    if _sha(protocol["dataset_path"]) != protocol["dataset_sha256"]:
        raise ValueError("Fixed fitter data changed")
    if any(
        _sha(path.parent / name) != value
        for name, value in protocol["input_sha256"].items()
    ):
        raise ValueError("Fixed fitter inputs changed")
    if any(
        _sha(path.parent / "source/pitwall_bench" / name) != value
        for name, value in protocol["snapshot_sha256"].items()
    ):
        raise ValueError("Fixed fitter frozen source changed")
    prior = json.loads((path.parent / "prior_v2_recipe.json").read_text())
    if prior.get("selected") != SELECTED or _json(prior.get("config")) != _json(
        asdict(direct.DirectConfig())
    ):
        raise ValueError("Fixed original recipe changed")
    return protocol, cfg


def _load_unsealed_bundle(model_dir, data_path, *, allow_mechanics=False):
    """Private fitter verification only; never a completed-model consumer API."""
    out = Path(model_dir)
    report = json.loads((out / "metrics.json").read_text())
    protocol, _ = verify_protocol(
        out / "protocol.json",
        report["protocol_sha256"],
        allow_mechanics=allow_mechanics,
    )
    if (
        report["fixed_fitter_version"] != FIXED_FITTER_VERSION
        or report["dependency_source_sha256"] != source_fingerprints()
        or report["fixed_fitter_source_sha256"]
        != source_fingerprints()["fixed_direct.py"]
        or report["selected"] != SELECTED
        or protocol["selected"] != SELECTED
        or _json(report["config"]) != _json(protocol["config"])
        or report["dataset_sha256"] != protocol["dataset_sha256"]
        or report["versions"] != protocol["versions"]
    ):
        raise ValueError("Fixed-direct dependency/selection identity differs")
    for field, filename in [
        ("model_sha256", "direct_bundle.joblib"),
        ("validation_predictions_sha256", "validation_predictions.parquet"),
        ("examples_sha256", "examples.parquet"),
        ("training_selection_sha256", "training_selection.csv"),
    ]:
        if report[field] != _sha(out / filename):
            raise ValueError("Fixed-direct reported artifact checksum differs")
    bundle = direct.load_direct_bundle(out, data_path)
    if bundle["selected"] != SELECTED or any(
        set(bundle["models"][head]) != {"extra_trees"} for head in SELECTED
    ):
        raise ValueError("Fixed-direct bundle contains reselected/extra model heads")
    return bundle


def _verify_completion(model_dir):
    out = Path(model_dir)
    required = ["run_state.json", "completion_receipt.json", "sha256_manifest.json"]
    if any(not (out / name).exists() for name in required):
        raise ValueError("Fixed-direct completion seal is absent")
    state = json.loads((out / "run_state.json").read_text())
    receipt = json.loads((out / "completion_receipt.json").read_text())
    if (
        state.get("phase") != "terminal"
        or receipt.get("status") != "complete"
        or state.get("completion_receipt_sha256")
        != _sha(out / "completion_receipt.json")
        or state.get("pid") != receipt.get("producer_pid")
        or state.get("process_creation_identity")
        != receipt.get("process_creation_identity")
    ):
        raise ValueError("Fixed-direct producer has not sealed completion")
    for field, filename in [
        ("manifest_sha256", "sha256_manifest.json"),
        ("metrics_sha256", "metrics.json"),
        ("model_sha256", "direct_bundle.joblib"),
        ("cpu_verification_sha256", "cpu_reload_verification.json"),
    ]:
        if receipt.get(field) != _sha(out / filename):
            raise ValueError("Fixed-direct completion receipt checksum differs")
    manifest = json.loads((out / "sha256_manifest.json").read_text())
    for name, digest in manifest.items():
        path = (out / name).resolve()
        if (
            not path.is_relative_to(out.resolve())
            or not path.is_file()
            or _sha(path) != digest
        ):
            raise ValueError("Fixed-direct completed artifact manifest differs")
    report = json.loads((out / "metrics.json").read_text())
    if receipt.get("protocol_sha256") != report["protocol_sha256"]:
        raise ValueError("Fixed-direct completion protocol binding differs")


def load_fixed_direct_bundle(model_dir, data_path, *, allow_mechanics=False):
    _verify_completion(model_dir)
    return _load_unsealed_bundle(model_dir, data_path, allow_mechanics=allow_mechanics)


def _cpu_prediction_parity(model_dir, bundle):
    out = Path(model_dir)
    examples = pd.read_parquet(out / "examples.parquet")
    validation = examples.loc[examples.split.eq("validation")]
    with threadpool_limits(limits=2):
        predicted = direct.predict_direct(bundle, validation)
    saved = pd.read_parquet(out / "validation_predictions.parquet")
    if (
        validation[["origin_row_id", "horizon"]].values.tolist()
        != saved[["origin_row_id", "horizon"]].values.tolist()
    ):
        raise ValueError("Fresh CPU target identities differ")
    errors = {
        column: float(
            np.max(np.abs(predicted[column].to_numpy() - saved[column].to_numpy()))
        )
        for column in predicted
    }
    if max(errors.values()) > 1e-8:
        raise ValueError("Fresh CPU fixed-direct reload predictions differ")
    result = {
        "device": "CPU",
        "pid": os.getpid(),
        "rows": len(validation),
        "max_abs_s": errors,
        "selected": bundle["selected"],
        "versions": _versions(),
    }
    return result


def verify_cpu(model_dir, data_path, *, allow_mechanics=False):
    # A public verification must not rewrite evidence in a sealed artifact.
    bundle = load_fixed_direct_bundle(
        model_dir, data_path, allow_mechanics=allow_mechanics
    )
    return _cpu_prediction_parity(model_dir, bundle)


def _verify_cpu_unsealed(model_dir, data_path, *, allow_mechanics=False):
    bundle = _load_unsealed_bundle(
        model_dir, data_path, allow_mechanics=allow_mechanics
    )
    result = _cpu_prediction_parity(model_dir, bundle)
    _write(Path(model_dir) / "cpu_reload_verification.json", result)
    return result


def fit_fixed_direct(protocol_path, expected_protocol_sha256, *, allow_mechanics=False):
    started = time.perf_counter()
    path = Path(protocol_path).resolve()
    out = path.parent
    protocol, cfg = verify_protocol(
        path, expected_protocol_sha256, allow_mechanics=allow_mechanics
    )
    if (out / "direct_bundle.joblib").exists() or (out / "metrics.json").exists():
        raise FileExistsError(
            "Fixed refit already exists; no implicit reselection/refit"
        )
    process = {
        "pid": os.getpid(),
        "process_creation_identity": _self_process_identity(),
        "phase": "running",
    }
    _write(out / "run_state.json", process)
    examples = pd.read_parquet(out / "examples.parquet")
    training = direct._sample_training(
        examples.loc[examples.split.eq("train")], cfg.max_train_rows, cfg.seed
    )
    selection = training[
        ["origin_row_id", "session_key", "start_lap", "horizon"]
    ].to_csv(index=False)
    if (
        hashlib.sha256(selection.encode()).hexdigest()
        != protocol["input_sha256"]["training_selection.csv"]
    ):
        raise ValueError("Canonical training selection differs from prepared identity")
    validation = examples.loc[examples.split.eq("validation")].copy()
    weights = (
        training["horizon"]
        .map(training.groupby("horizon").size())
        .rdiv(len(training) / training.horizon.nunique())
        .to_numpy(float)
    )
    models = {"terminal": {}, "average": {}}
    bundle = {
        "method_version": direct.METHOD_VERSION,
        "features": direct.DIRECT_FEATURES,
        "horizons": list(cfg.horizons),
        "selected": dict(SELECTED),
        "models": models,
    }
    fit_times = {}
    for head, label in (
        ("terminal", "terminal_delta_s"),
        ("average", "average_delta_s"),
    ):
        verify_protocol(path, expected_protocol_sha256, allow_mechanics=allow_mechanics)
        model = Pipeline(
            [
                ("features", direct._preprocessor()),
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=cfg.extra_trees,
                        max_depth=cfg.tree_max_depth,
                        min_samples_leaf=cfg.tree_min_leaf,
                        max_features=0.85,
                        bootstrap=True,
                        max_samples=0.7,
                        n_jobs=cfg.cpu_threads,
                        random_state=cfg.seed,
                    ),
                ),
            ]
        )
        before = time.perf_counter()
        with threadpool_limits(limits=cfg.cpu_threads):
            model.fit(
                training[direct.DIRECT_FEATURES],
                training[label],
                model__sample_weight=weights,
            )
        models[head]["extra_trees"] = model
        fit_times[head] = time.perf_counter() - before
        print(
            json.dumps(
                {
                    "event": "fixed_direct_fit",
                    "head": head,
                    "training_rows": len(training),
                    "fit_seconds": fit_times[head],
                }
            ),
            flush=True,
        )
        verify_protocol(path, expected_protocol_sha256, allow_mechanics=allow_mechanics)
    with threadpool_limits(limits=cfg.cpu_threads):
        predicted = direct.predict_direct(bundle, validation)
    scores = direct.score_predictions(validation, predicted)
    candidate_scores = {
        head: {
            "extra_trees": float(
                np.mean(
                    [
                        row[
                            "terminal_mae_s"
                            if head == "terminal"
                            else "average_pace_mae_s"
                        ]
                        for row in scores.values()
                    ]
                )
            )
        }
        for head in SELECTED
    }
    saved = (
        validation[
            [
                "origin_row_id",
                "session_key",
                "driver_number",
                "start_lap",
                "session_date",
                "horizon",
                "target_terminal_lap_time_s",
                "target_average_pace_s",
                "target_cumulative_time_s",
            ]
        ]
        .copy()
        .join(predicted)
    )
    saved.to_parquet(out / "validation_predictions.parquet", index=False)
    joblib.dump(bundle, out / "direct_bundle.joblib", compress=3)
    verify_protocol(path, expected_protocol_sha256, allow_mechanics=allow_mechanics)
    report = {
        "method_version": direct.METHOD_VERSION,
        "fixed_fitter_version": FIXED_FITTER_VERSION,
        "config": asdict(cfg),
        "dataset_sha256": protocol["dataset_sha256"],
        "protocol_sha256": expected_protocol_sha256,
        "source_sha256": direct._fingerprints(),
        "dependency_source_sha256": protocol["source_sha256"],
        "fixed_fitter_source_sha256": protocol["source_sha256"]["fixed_direct.py"],
        "versions": protocol["versions"],
        **{
            field: _sha(out / filename)
            for field, filename in [
                ("model_sha256", "direct_bundle.joblib"),
                ("validation_predictions_sha256", "validation_predictions.parquet"),
                ("examples_sha256", "examples.parquet"),
                ("training_selection_sha256", "training_selection.csv"),
            ]
        },
        "training_rows_available": protocol["training_rows_available"],
        "training_rows_used": len(training),
        "validation_rows": len(validation),
        "selected": dict(SELECTED),
        "candidate_scores": candidate_scores,
        "selection": protocol["selection"],
        "sampling": protocol["sampling"],
        "validation": scores,
        "coverage": protocol["coverage"],
        "test_status": protocol["test_status"],
        "fit_seconds": fit_times,
        "estimand": "retrospectively clean unchanged-stint, compound and continuous-age numbered-lap continuation windows",
        "limitations": [
            "Fixed prior recipe; no new validation selection",
            "Separate terminal/average summaries are not coherent sampled trajectories",
            "Conditional continuation only; no causal pit counterfactual or calibrated multihorizon interval",
        ],
        "elapsed_seconds": time.perf_counter() - started,
    }
    _write(out / "metrics.json", report)
    environment = dict(os.environ, PYTHONPATH=str(out / "source"))
    command = [
        sys.executable,
        "-m",
        "pitwall_bench.fixed_direct",
        "_verify-internal",
        "--output",
        str(out),
        "--data",
        protocol["dataset_path"],
    ]
    if allow_mechanics:
        command.append("--allow-mechanics")
    result = subprocess.run(
        command,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    if result.returncode:
        process.update(phase="failed", error="Fresh CPU verification failed")
        _write(out / "run_state.json", process)
        raise RuntimeError(f"Fresh CPU fixed-direct reload failed: {result.stderr}")
    verify_protocol(path, expected_protocol_sha256, allow_mechanics=allow_mechanics)
    _write(
        out / "sha256_manifest.json",
        {
            str(p.relative_to(out)).replace("\\", "/"): _sha(p)
            for p in out.rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and p.name
            not in {"run_state.json", "sha256_manifest.json", "completion_receipt.json"}
        },
    )
    verify_protocol(path, expected_protocol_sha256, allow_mechanics=allow_mechanics)
    _write(
        out / "completion_receipt.json",
        {
            "status": "complete",
            "protocol_sha256": expected_protocol_sha256,
            "producer_pid": process["pid"],
            "process_creation_identity": process["process_creation_identity"],
            "manifest_sha256": _sha(out / "sha256_manifest.json"),
            "metrics_sha256": _sha(out / "metrics.json"),
            "model_sha256": _sha(out / "direct_bundle.joblib"),
            "cpu_verification_sha256": _sha(out / "cpu_reload_verification.json"),
        },
    )
    process.update(
        phase="terminal",
        elapsed_seconds=time.perf_counter() - started,
        completion_receipt_sha256=_sha(out / "completion_receipt.json"),
    )
    _write(out / "run_state.json", process)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--data", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--prior-recipe", type=Path, required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("--protocol", type=Path, required=True)
    fit.add_argument("--expected-protocol-sha256", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--output", type=Path, required=True)
    verify.add_argument("--data", type=Path, required=True)
    verify.add_argument("--allow-mechanics", action="store_true")
    internal = commands.add_parser("_verify-internal", help=argparse.SUPPRESS)
    internal.add_argument("--output", type=Path, required=True)
    internal.add_argument("--data", type=Path, required=True)
    internal.add_argument("--allow-mechanics", action="store_true")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze_fixed_direct(args.data, args.output, args.prior_recipe)
        print(
            json.dumps(
                {
                    "protocol": str(args.output / "protocol.json"),
                    "protocol_sha256": _sha(args.output / "protocol.json"),
                }
            ),
            flush=True,
        )
    elif args.command == "fit":
        report = fit_fixed_direct(args.protocol, args.expected_protocol_sha256)
        print(
            json.dumps(
                {"selected": report["selected"], "validation": report["validation"]}
            ),
            flush=True,
        )
    elif args.command == "verify":
        print(
            json.dumps(
                verify_cpu(args.output, args.data, allow_mechanics=args.allow_mechanics)
            ),
            flush=True,
        )
    else:
        print(
            json.dumps(
                _verify_cpu_unsealed(
                    args.output, args.data, allow_mechanics=args.allow_mechanics
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
