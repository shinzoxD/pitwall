"""Retrospective postselection expanding-origin diagnostics inside original TRAIN.

The fixed original 70-session catalog assigns 41 races to TRAIN. Only those
raw observations are read into a feature frame. Later original validation,
calibration and test observations never enter this module's feature builder.
Configurations were already selected using later original validation evidence:
this diagnostic is not an unbiased prospective evaluation or a model selector.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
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
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .forecast import (FEATURES, FEATURE_CATEGORICAL, CausalBaselineResidual,
    assign_splits, build_features, make_preprocessor)

METHOD_VERSION = "postselection_train_only_expanding_v3_quality_v3"
FIXED_DATASET_SHA256 = "5ff6b431afc58b6fb14c483a3cc5c9970cbf18a102caa8261327288ef19f8955"
FOLDS = ((15, 8), (23, 8), (31, 10))
PREDICTIONS = ("catboost", "extra_trees", "true_last", "median3", "median5", "drift")
SOURCES = ("__init__.py", "rolling_backtest.py", "forecast.py", "campaign.py")
INPUTS = ("training_raw.parquet", "training_features.parquet", "original_catalog.csv",
    "fold_membership.parquet", "cache_independence.json")
ROLE = "retrospective_POSTSELECTION_expanding_origin_diagnostic"
SELECTION_CAVEAT = "Configs were chosen using later original validation evidence; this is not an unbiased prospective evaluation. Outer results cannot change original selected models or this fixed screen."
PROTOCOL_FIELDS = {"method_version", "created_utc", "role", "selection_caveat", "dataset_path",
    "dataset_sha256", "source_sha256", "versions", "config", "feature_allowlist",
    "original_catalog_sessions", "original_train_sessions", "folds", "input_sha256", "catboost",
    "extra_trees", "comparators", "target_cohort", "forbidden_observations", "original_models_unchanged",
    "final_2025_2026_targets_used", "gpu_reproducibility", "resource_bounds",
    "preparation_elapsed_seconds", "preparation_process_memory"}


@dataclass(frozen=True)
class RollingConfig:
    device: str = "GPU"
    cpu_threads: int = 2
    gpu_ram_part: float = .30
    catboost_iterations: int = 3000
    early_stopping_rounds: int = 150
    extra_trees_estimators: int = 250
    bootstrap_repetitions: int = 2000
    mechanics_only: bool = False

    def __post_init__(self):
        if type(self.mechanics_only) is not bool:
            raise ValueError("Mechanics mode must be explicit boolean")
        if self.device not in {"CPU", "GPU"} or type(self.cpu_threads) is not int or self.cpu_threads not in (1, 2):
            raise ValueError("Device must be CPU/GPU and CPU threads bounded at two")
        if self.gpu_ram_part != .30:
            raise ValueError("Declared GPU memory fraction is .30")
        if any(type(x) is not int or x < 1 for x in (self.catboost_iterations,
                self.early_stopping_rounds, self.extra_trees_estimators, self.bootstrap_repetitions)):
            raise ValueError("Iteration, tree, patience and bootstrap counts must be positive integers")
        if not self.mechanics_only and (self.catboost_iterations, self.early_stopping_rounds,
                self.extra_trees_estimators, self.cpu_threads, self.bootstrap_repetitions) != (3000, 150, 250, 2, 2000):
            raise ValueError("Production diagnostic uses the fixed predeclared configuration")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def source_identity():
    package = Path(__file__).resolve().parent
    return {name: _sha(package / name) for name in SOURCES}


def runtime_identity():
    import catboost
    import sklearn
    return {"python": platform.python_version(), "catboost": catboost.__version__,
        "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}


def declared_folds():
    return [{"fold": i, "prefix_sessions": p, "outer_sessions": b,
        "inner_train_sessions": int(np.floor(.8 * p)), "inner_validation_sessions": p - int(np.floor(.8 * p))}
        for i, (p, b) in enumerate(FOLDS)]


def model_tables(cfg):
    return {"catboost": {"depth": 6, "loss": "MAE", "learning_rate": .035, "l2_leaf_reg": 10.,
        "border_count": 128, "max_ctr_complexity": 1, "counter_calc_method": "SkipTest", "seed": 17,
        "tree_selection": "earliest80percent of prefix fit; latest20percent inner validation only; refit exactlyTtrees on entire prefix without any eval_set"},
        "extra_trees": {"trees": cfg.extra_trees_estimators, "max_depth": 15, "min_samples_leaf": 8,
            "max_features": .85, "seed": 17, "preprocessing": "fit only on entire same prefix; unknown categories ignored"}}


def _valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_protocol(protocol, allow_mechanics=False):
    """A checksum does not authorize a different fold/configuration schema."""
    if set(protocol) != PROTOCOL_FIELDS or set(protocol.get("config", {})) != set(RollingConfig.__dataclass_fields__):
        raise ValueError("Exact frozen protocol/config schema required")
    cfg = RollingConfig(**protocol["config"])
    if cfg.mechanics_only and not allow_mechanics:
        raise ValueError("Mechanics protocol cannot implicitly replace the production screen")
    if protocol["method_version"] != METHOD_VERSION or protocol["role"] != ROLE or protocol["selection_caveat"] != SELECTION_CAVEAT:
        raise ValueError("Diagnostic method/role/selection semantics differ")
    if _canonical(protocol["folds"]) != _canonical(declared_folds()):
        raise ValueError("Exactly the three declared chronological folds are required")
    if set(protocol["input_sha256"]) != set(INPUTS) or set(protocol["source_sha256"]) != set(SOURCES):
        raise ValueError("Exact input/source identity key sets required")
    if any(not _valid_digest(v) for v in [protocol["dataset_sha256"], *protocol["input_sha256"].values(), *protocol["source_sha256"].values()]):
        raise ValueError("Malformed frozen identity digest")
    if not cfg.mechanics_only and protocol["dataset_sha256"] != FIXED_DATASET_SHA256:
        raise ValueError("Production dataset identity differs from fixed quality-v3")
    if protocol["feature_allowlist"] != FEATURES or protocol["comparators"] != list(PREDICTIONS):
        raise ValueError("Exact declared feature/model tables required")
    tables = model_tables(cfg)
    if any(_canonical(protocol[name]) != _canonical(table) for name, table in tables.items()):
        raise ValueError("Declared model parameters were changed")
    bounds = {"cpu_threads": cfg.cpu_threads, "gpu_ram_part": .30,
        "max_inner_trees": cfg.catboost_iterations, "extra_trees": cfg.extra_trees_estimators}
    if _canonical(protocol["resource_bounds"]) != _canonical(bounds):
        raise ValueError("Declared resource bounds were changed")
    if (protocol["original_catalog_sessions"] != 70 or len(protocol["original_train_sessions"]) != 41
            or len(set(protocol["original_train_sessions"])) != 41
            or any(type(key) is not int for key in protocol["original_train_sessions"])
            or protocol["original_models_unchanged"] is not True
            or protocol["final_2025_2026_targets_used"] is not False):
        raise ValueError("Original catalog/TRAIN scope/mode differs")
    return cfg


def verify_seal(protocol_path, expected_sha256, protocol, allow_mechanics=False):
    """Recheck immutable expected identities, never bless a newly read digest."""
    path = Path(protocol_path)
    payload = path.read_bytes()
    if not _valid_digest(expected_sha256) or hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Frozen protocol checksum changed")
    if _canonical(json.loads(payload)) != _canonical(protocol):
        raise ValueError("In-memory protocol differs from the sealed document")
    if (path.parent / "protocol.sha256").read_text().strip() != expected_sha256:
        raise ValueError("Protocol sidecar differs from external expected digest")
    cfg = validate_protocol(protocol, allow_mechanics)
    if source_identity() != protocol["source_sha256"] or runtime_identity() != protocol["versions"]:
        raise ValueError("Diagnostic source/runtime identity changed; use the frozen source")
    if any(_sha(path.parent / "source/pitwall_bench" / name) != protocol["source_sha256"][name] for name in SOURCES):
        raise ValueError("Frozen source snapshot changed")
    if _sha(protocol["dataset_path"]) != protocol["dataset_sha256"]:
        raise ValueError("Original data checksum changed")
    if any(_sha(path.parent / name) != protocol["input_sha256"][name] for name in INPUTS):
        raise ValueError("Frozen TRAIN inputs/membership changed")
    catalog = pd.read_csv(path.parent / "original_catalog.csv")
    if set(catalog) != {"session_key", "session_date", "split", "original_session_position"}:
        raise ValueError("Original catalog schema differs")
    canonical_catalog = original_catalog(catalog)
    if (catalog.session_key.tolist() != canonical_catalog.session_key.tolist()
            or catalog.split.tolist() != canonical_catalog.split.tolist()
            or catalog.original_session_position.tolist() != canonical_catalog.original_session_position.tolist()
            or protocol["original_train_sessions"] != canonical_catalog.loc[canonical_catalog.split.eq("train"), "session_key"].tolist()):
        raise ValueError("Original catalog/TRAIN membership was redefined")
    return cfg


def process_memory():
    """Measured process memory, including imports/cache; not a hard RAM cap."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
            kernel, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
            data = Counters(); data.cb = ctypes.sizeof(data)
            if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(data), data.cb):
                raise OSError("Process memory query failed")
            return {"available": True, "peak_working_set_bytes": int(data.PeakWorkingSetSize),
                "working_set_bytes": int(data.WorkingSetSize)}
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"available": True, "peak_working_set_bytes": int(peak * (1 if sys.platform == "darwin" else 1024))}
    except (ImportError, OSError):
        return {"available": False}


def original_catalog(metadata: pd.DataFrame) -> pd.DataFrame:
    """Metadata only: freeze the original full-catalog split before filtering."""
    catalog = metadata[["session_key", "session_date"]].copy()
    catalog["session_date"] = pd.to_datetime(catalog.session_date, utc=True, errors="raise")
    catalog = catalog.groupby("session_key", as_index=False).session_date.min().sort_values(
        ["session_date", "session_key"], kind="stable").reset_index(drop=True)
    if len(catalog) != 70 or catalog.session_date.isna().any():
        raise ValueError("This fixed diagnostic requires the original70-session catalog")
    catalog = assign_splits(catalog, catalog)
    catalog["original_session_position"] = np.arange(len(catalog))
    train = catalog.loc[catalog.split.eq("train")]
    if len(train) != 41 or not train.session_date.dt.year.isin([2023, 2024]).all():
        raise ValueError("Original TRAIN must contain41 chronologically first2023–24 sessions")
    return catalog


def training_features(raw: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """Filter with the frozen catalog BEFORE invoking the causal builder."""
    keys = catalog.loc[catalog.split.eq("train"), "session_key"]
    selected = raw.loc[raw.session_key.isin(keys)].copy()
    if set(selected.session_key.unique()) != set(keys):
        raise ValueError("Original training observation sessions are missing")
    frame = build_features(selected)
    frame = frame.loc[frame.target_eligible & np.isfinite(frame.target_lap_time)].copy()
    positions = catalog.set_index("session_key").original_session_position.to_dict()
    frame["original_session_position"] = frame.session_key.map(positions).astype(int)
    if frame.row_id.duplicated().any() or not frame.original_session_position.between(0, 40).all():
        raise ValueError("Cached target identity escaped original TRAIN")
    return frame.sort_values(["original_session_position", "driver_number", "lap_number"], kind="stable").reset_index(drop=True)


def matrix_sha(frame):
    columns = ["row_id", "session_key", "prediction_time", "label_available_at", "target_lap_time", *FEATURES]
    return hashlib.sha256(frame[columns].to_csv(index=False, float_format="%.17g",
        na_rep="NaN", lineterminator="\n").encode()).hexdigest()


def prove_cache_independence(raw_train: pd.DataFrame, cached: pd.DataFrame, catalog: pd.DataFrame) -> list[dict]:
    """Check real prefix matrices after removing or poisoning later races."""
    results = []
    keys = catalog.loc[catalog.split.eq("train"), "session_key"].tolist()
    for prefix, _ in FOLDS:
        prefix_keys = set(keys[:prefix])
        expected = cached.loc[cached.session_key.isin(prefix_keys)].reset_index(drop=True)
        # Keep the frozen41-session mapping while rebuilding a subset directly.
        removed = build_features(raw_train.loc[raw_train.session_key.isin(prefix_keys)])
        removed = removed.loc[removed.target_eligible & np.isfinite(removed.target_lap_time)].sort_values(
            ["session_date", "session_key", "driver_number", "lap_number"], kind="stable").reset_index(drop=True)
        poisoned = raw_train.copy(deep=True)
        mask = ~poisoned.session_key.isin(prefix_keys)
        poisoned.loc[mask, "lap_duration"] = np.nan
        poisoned.loc[mask, "compound"] = "POISONED_SUFFIX"
        poisoned.loc[mask, "is_clean_target"] = False
        poisoned.loc[mask, "date_start"] = pd.NaT
        changed = build_features(poisoned)
        changed = changed.loc[changed.session_key.isin(prefix_keys) & changed.target_eligible &
            np.isfinite(changed.target_lap_time)].sort_values(
            ["session_date", "session_key", "driver_number", "lap_number"], kind="stable").reset_index(drop=True)
        expected = expected.sort_values(["session_date", "session_key", "driver_number", "lap_number"], kind="stable").reset_index(drop=True)
        digest = matrix_sha(expected)
        if digest != matrix_sha(removed) or digest != matrix_sha(changed):
            raise ValueError("Prefix features changed when later-session observations changed")
        results.append({"prefix_sessions": prefix, "rows": len(expected), "matrix_sha256": digest,
            "suffix_removed_identical": True, "suffix_poisoned_identical": True})
    return results


def fold_frames(features, prefix, block):
    inner_end = int(np.floor(.8 * prefix))
    subsets = {"inner_train": features.loc[features.original_session_position.lt(inner_end)].copy(),
        "inner_validation": features.loc[features.original_session_position.between(inner_end, prefix - 1)].copy(),
        "prefix_refit": features.loc[features.original_session_position.lt(prefix)].copy(),
        "outer_evaluation": features.loc[features.original_session_position.between(prefix, prefix + block - 1)].copy()}
    for name, frame in subsets.items():
        if frame.empty or frame.row_id.duplicated().any():
            raise ValueError(f"Invalid or empty fold identity: {name}")
    assert_earlier(subsets["inner_train"], subsets["inner_validation"])
    assert_earlier(subsets["prefix_refit"], subsets["outer_evaluation"])
    return subsets


def assert_earlier(fit, evaluation):
    if set(fit.row_id) & set(evaluation.row_id) or set(fit.session_key) & set(evaluation.session_key):
        raise ValueError("Fit/evaluation identities overlap")
    if fit.original_session_position.max() >= evaluation.original_session_position.min():
        raise ValueError("Fit sessions are not strictly earlier")
    if pd.to_datetime(fit.label_available_at, utc=True).max() >= pd.to_datetime(evaluation.prediction_time, utc=True).min():
        raise ValueError("Fitted labels were not available before evaluation starts")


def freeze_protocol(data_path, output_dir, config: RollingConfig | None = None):
    """Prepare metadata/TRAIN-only immutable inputs; does not fit any model."""
    cfg = config or RollingConfig()
    source, out = Path(data_path).resolve(), Path(output_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Preserve the existing diagnostic protocol/output")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    dataset_digest = _sha(source)
    if not cfg.mechanics_only and dataset_digest != FIXED_DATASET_SHA256:
        raise ValueError("Production diagnostic requires the frozen quality-v3 original70-session dataset")
    hashes, versions = source_identity(), runtime_identity()
    catalog = original_catalog(pd.read_parquet(source, columns=["session_key", "session_date"]))
    train_keys = catalog.loc[catalog.split.eq("train"), "session_key"].tolist()
    # PyArrow predicate filtering precedes pandas observation construction.
    raw = pd.read_parquet(source, filters=[("session_key", "in", train_keys)])
    if set(raw.session_key.unique()) != set(train_keys):
        raise ValueError("Predicate-filtered raw observations escaped the frozen TRAIN catalog")
    with threadpool_limits(limits=cfg.cpu_threads):
        features = training_features(raw, catalog)
        independence = prove_cache_independence(raw, features, catalog)
    raw.to_parquet(out / "training_raw.parquet", index=False)
    features.to_parquet(out / "training_features.parquet", index=False)
    catalog.to_csv(out / "original_catalog.csv", index=False)
    frozen = out / "source/pitwall_bench"
    frozen.mkdir(parents=True)
    package = Path(__file__).resolve().parent
    for name in SOURCES:
        shutil.copy2(package / name, frozen / name)
    if source_identity() != hashes or any(_sha(frozen / name) != digest for name, digest in hashes.items()):
        raise ValueError("Source changed while freezing protocol")
    membership = []
    for index, (prefix, block) in enumerate(FOLDS):
        frames = fold_frames(features, prefix, block)
        for role, frame in frames.items():
            part = frame[["row_id", "session_key", "original_session_position", "prediction_time", "label_available_at"]].copy()
            part["fold"], part["role"] = index, role
            membership.append(part)
    pd.concat(membership, ignore_index=True).to_parquet(out / "fold_membership.parquet", index=False)
    _write(out / "cache_independence.json", independence)
    inputs = {name: _sha(out / name) for name in INPUTS}
    protocol = {"method_version": METHOD_VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
        "role": ROLE, "selection_caveat": SELECTION_CAVEAT,
        "dataset_path": str(source), "dataset_sha256": dataset_digest, "source_sha256": hashes,
        "versions": versions, "config": asdict(cfg), "feature_allowlist": FEATURES,
        "original_catalog_sessions": 70, "original_train_sessions": [int(x) for x in train_keys],
        "folds": declared_folds(), "input_sha256": inputs, **model_tables(cfg),
        "comparators": list(PREDICTIONS), "target_cohort": "exact common eligible outer rows; no per-model target filtering",
        "forbidden_observations": "original validation/calibration/test raw observations never constructed; only their ID/date metadata defines the original split",
        "original_models_unchanged": True, "final_2025_2026_targets_used": False,
        "gpu_reproducibility": "native GPU refits are nondeterministic; CPU artifact reload is checked separately",
        "resource_bounds": {"cpu_threads": cfg.cpu_threads, "gpu_ram_part": .30,
            "max_inner_trees": cfg.catboost_iterations, "extra_trees": cfg.extra_trees_estimators},
        "preparation_elapsed_seconds": time.perf_counter() - started,
        "preparation_process_memory": process_memory()}
    if _sha(source) != dataset_digest:
        raise ValueError("Dataset changed while freezing TRAIN-only inputs")
    _write(out / "protocol.json", protocol)
    (out / "protocol.sha256").write_text(_sha(out / "protocol.json") + "\n", encoding="utf-8")
    validate_protocol(protocol, allow_mechanics=cfg.mechanics_only)
    return protocol


def _cb_parameters(cfg, trees, directory, identity):
    params = dict(iterations=trees, depth=6, loss_function="MAE", eval_metric="MAE",
        learning_rate=.035, l2_leaf_reg=10., random_seed=17, thread_count=cfg.cpu_threads,
        task_type=cfg.device, border_count=128, max_ctr_complexity=1,
        counter_calc_method="SkipTest", train_dir=str(directory.resolve()),
        metadata={"rolling_identity": _canonical(identity)})
    if cfg.device == "GPU":
        params.update(devices="0", gpu_ram_part=cfg.gpu_ram_part)
    return params


def fit_prefix(frames, output_dir, cfg, identity):
    """Only prefix/inner frames are accepted; no outer frame enters fitting."""
    from catboost import CatBoostRegressor
    out = Path(output_dir)
    inner, valid, prefix = (frames[name] for name in ("inner_train", "inner_validation", "prefix_refit"))
    assert_earlier(inner, valid)
    if (set(inner.row_id) | set(valid.row_id)) != set(prefix.row_id):
        raise ValueError("Inner folds do not partition the entire prefix")
    residual = lambda frame: frame.target_lap_time.to_numpy(float) - frame.prior_clean_median_5.to_numpy(float)
    selector = CatBoostRegressor(**_cb_parameters(cfg, cfg.catboost_iterations, out / "inner_logs", {**identity, "role": "inner_selection"}))
    selector.fit(inner[FEATURES], residual(inner), cat_features=FEATURE_CATEGORICAL,
        eval_set=(valid[FEATURES], residual(valid)), early_stopping_rounds=cfg.early_stopping_rounds,
        use_best_model=True, verbose=False)
    trees = int(selector.tree_count_)
    if not 1 <= trees <= cfg.catboost_iterations:
        raise ValueError("Invalid inner-selected tree count")
    selector.save_model(str(out / "inner_selection.cbm"))
    _write(out / "inner_learning_history.json", selector.get_evals_result())
    refit = CatBoostRegressor(**_cb_parameters(cfg, trees, out / "refit_logs", {**identity, "role": "entire_prefix_refit", "selected_trees": trees}))
    # No evaluation set or early-stopping argument is supplied to this refit.
    refit.fit(prefix[FEATURES], residual(prefix), cat_features=FEATURE_CATEGORICAL,
        use_best_model=False, verbose=False)
    if int(refit.tree_count_) != trees:
        raise ValueError("Entire-prefix native refit changed selectedT")
    refit.save_model(str(out / "refit.cbm"))
    _write(out / "refit_learning_history.json", refit.get_evals_result())
    et = Pipeline([("features", make_preprocessor()), ("model", ExtraTreesRegressor(
        n_estimators=cfg.extra_trees_estimators, max_depth=15, min_samples_leaf=8,
        max_features=.85, random_state=17, n_jobs=cfg.cpu_threads))])
    with threadpool_limits(limits=cfg.cpu_threads):
        et.fit(prefix[FEATURES], residual(prefix))
    joblib.dump({"model": et, "identity": identity, "features": FEATURES}, out / "extra_trees.joblib")
    details = {"selected_trees": trees, "inner_best_iteration": int(selector.get_best_iteration()),
        "inner_train_rows": len(inner), "inner_validation_rows": len(valid), "entire_prefix_refit_rows": len(prefix),
        "inner_train_matrix_sha256": matrix_sha(inner), "inner_validation_matrix_sha256": matrix_sha(valid),
        "prefix_matrix_sha256": matrix_sha(prefix), "refit_eval_set": None,
        "fit_process_memory": process_memory(),
        "native_refit_parameters": refit.get_all_params(), "extra_trees_parameters": et["model"].get_params()}
    _write(out / "fit_details.json", details)
    return refit, et, details


def _predict_models(native, et, frame, threads):
    baseline = frame.prior_clean_median_5.to_numpy(float)
    with threadpool_limits(limits=threads):
        return {"catboost": baseline + native.predict(frame[FEATURES], thread_count=threads),
            "extra_trees": baseline + et.predict(frame[FEATURES])}


def verify_fold_cpu(fold_dir):
    """Fresh-process native CPU/portable sklearn reload on stored outer inputs."""
    from catboost import CatBoostRegressor
    out = Path(fold_dir)
    descriptor = json.loads((out / "artifact_identity.json").read_text())
    if any(_sha(out / name) != digest for name, digest in descriptor["sha256"].items()):
        raise ValueError("Fold artifact checksum mismatch")
    reference = pd.read_parquet(out / "predictions.parquet")
    frame = pd.read_parquet(out / "outer_features.parquet")
    if reference.row_id.tolist() != frame.row_id.tolist():
        raise ValueError("Reload verification target identities differ")
    native = CatBoostRegressor()
    native.load_model(str(out / "refit.cbm"))
    bundle = joblib.load(out / "extra_trees.joblib")
    if bundle["identity"] != descriptor["identity"] or bundle["features"] != FEATURES:
        raise ValueError("Portable tree identity/feature contract differs")
    expected_native = {**descriptor["identity"], "role": "entire_prefix_refit", "selected_trees": descriptor["selected_trees"]}
    if native.feature_names_ != FEATURES or native.get_metadata().get("rolling_identity") != _canonical(expected_native):
        raise ValueError("Native embedded identity/feature contract differs")
    predicted = _predict_models(native, bundle["model"], frame, 2)
    errors = {name: float(np.max(np.abs(values - reference[name].to_numpy(float)))) for name, values in predicted.items()}
    if max(errors.values()) > 1e-8:
        raise ValueError("Fresh CPU artifact reload predictions differ")
    result = {"fresh_process_pid": os.getpid(), "device": "CPU", "rows": len(frame), "max_abs_s": errors,
        "native_trees": int(native.tree_count_), "native_features": native.feature_names_}
    _write(out / "cpu_reload_verification.json", result)
    return result


def error_summary(y, prediction):
    signed = np.asarray(prediction, float) - np.asarray(y, float)
    if not np.isfinite(signed).all():
        raise ValueError("A model/reference failed the common finite target cohort")
    absolute = np.abs(signed)
    return {"n": len(signed), "mae_s": float(absolute.mean()), "rmse_s": float(np.sqrt(np.mean(signed**2))),
        "median_absolute_error_s": float(np.median(absolute)), "p90_absolute_error_s": float(np.quantile(absolute, .9)),
        "p95_absolute_error_s": float(np.quantile(absolute, .95)), "p99_absolute_error_s": float(np.quantile(absolute, .99)),
        "signed_bias_s": float(signed.mean())}


def summarize_block(predictions, repetitions=2000, seed=571):
    sessions = sorted(predictions.session_key.unique())
    if len(sessions) < 2:
        raise ValueError("Whole-race uncertainty needs at least two race groups")
    indexes = np.random.default_rng(seed).integers(len(sessions), size=(repetitions, len(sessions)))
    metrics, per_race, uncertainty = {}, [], {}
    for name in PREDICTIONS:
        y, point = predictions.target_lap_time.to_numpy(float), predictions[name].to_numpy(float)
        metrics[name] = error_summary(y, point)
        sums, bias, counts = [], [], []
        for session in sessions:
            group = predictions.loc[predictions.session_key.eq(session)]
            row = error_summary(group.target_lap_time, group[name])
            per_race.append({"session_key": int(session), "model": name, **row})
            sums.append(row["mae_s"] * row["n"]); bias.append(row["signed_bias_s"] * row["n"]); counts.append(row["n"])
        counts, sums, bias = np.array(counts), np.array(sums), np.array(bias)
        denominator = counts[indexes].sum(1)
        uncertainty[name] = {"mae_race_bootstrap_ci95_s": np.quantile(sums[indexes].sum(1) / denominator, [.025, .975]).tolist(),
            "bias_race_bootstrap_ci95_s": np.quantile(bias[indexes].sum(1) / denominator, [.025, .975]).tolist(),
            "race_balanced_mae_s": float(np.mean(sums / counts)), "paired_mae": {}}
        for reference in PREDICTIONS:
            if reference == name:
                continue
            difference = np.abs(point - y) - np.abs(predictions[reference].to_numpy(float) - y)
            grouped = pd.DataFrame({"session_key": predictions.session_key, "difference": difference}).groupby("session_key").difference.agg(["sum", "count", "mean"]).reindex(sessions)
            samples = grouped["sum"].to_numpy()[indexes].sum(1) / denominator
            uncertainty[name]["paired_mae"][reference] = {"model_minus_reference_s": float(difference.mean()),
                "race_balanced_difference_s": float(grouped["mean"].mean()), "ci95_s": np.quantile(samples, [.025, .975]).tolist()}
    return {"metrics": metrics, "uncertainty": uncertainty, "races": len(sessions),
        "bootstrap_repetitions": repetitions, "bootstrap_seed": seed,
        "uncertainty_scope": "Whole-race descriptive resampling conditional on the fixed fitted models after retrospective configuration selection; few nonrandom races, correlated folds and multiple unadjusted contrasts; negative paired difference favors the model; no prospective/confirmatory claim"}, per_race


def run_backtest(protocol_path, expected_protocol_sha256, *, allow_mechanics=False):
    """Fit exactly the three declared folds; never update original models."""
    started = time.perf_counter()
    protocol_path = Path(protocol_path).resolve()
    out = protocol_path.parent
    payload = protocol_path.read_bytes()
    if not _valid_digest(expected_protocol_sha256) or hashlib.sha256(payload).hexdigest() != expected_protocol_sha256:
        raise ValueError("Frozen protocol checksum changed")
    protocol = json.loads(payload)
    cfg = verify_seal(protocol_path, expected_protocol_sha256, protocol, allow_mechanics)
    if (out / "report.json").exists() or (out / "fold-0").exists():
        raise FileExistsError("No implicit refit/restart of an existing diagnostic")
    features = pd.read_parquet(out / "training_features.parquet")
    if not features.original_session_position.between(0, 40).all():
        raise ValueError("A cached row escaped original TRAIN")
    from .campaign import process_identity
    process = {"pid": os.getpid(), "process_creation_identity": process_identity(os.getpid()), "phase": "running"}
    _write(out / "run_state.json", process)
    results, predictions_all, race_metrics = [], [], []
    for fold in protocol["folds"]:
        verify_seal(protocol_path, expected_protocol_sha256, protocol, allow_mechanics)
        directory = out / f"fold-{fold['fold']}"
        directory.mkdir()
        frames = fold_frames(features, fold["prefix_sessions"], fold["outer_sessions"])
        identity = {"method_version": METHOD_VERSION, "protocol_sha256": expected_protocol_sha256,
            "fold": fold, "source_sha256": protocol["source_sha256"], "dataset_sha256": protocol["dataset_sha256"],
            "prefix_matrix_sha256": matrix_sha(frames["prefix_refit"])}
        print(json.dumps({"phase": "fit", "fold": fold["fold"], "prefix_rows": len(frames["prefix_refit"])}), flush=True)
        native, et, details = fit_prefix({name: frames[name] for name in ("inner_train", "inner_validation", "prefix_refit")}, directory, cfg, identity)
        verify_seal(protocol_path, expected_protocol_sha256, protocol, allow_mechanics)
        outer = frames["outer_evaluation"]
        predicted = _predict_models(native, et, outer, cfg.cpu_threads)
        predicted.update(true_last=outer.prior_clean_last.to_numpy(float), median3=outer.prior_clean_median_3.to_numpy(float),
            median5=outer.prior_clean_median_5.to_numpy(float),
            drift=outer.prior_clean_median_5.to_numpy(float) + CausalBaselineResidual("drift").predict(outer[FEATURES]))
        saved = outer[["row_id", "session_key", "session_date", "driver_number", "lap_number", "original_session_position", "target_lap_time"]].copy()
        saved["fold"] = fold["fold"]
        for name, values in predicted.items():
            if len(values) != len(outer) or not np.isfinite(values).all():
                raise ValueError("Prediction cohort mismatch; no model-specific deletion permitted")
            saved[name] = values
        outer.to_parquet(directory / "outer_features.parquet", index=False)
        saved.to_parquet(directory / "predictions.parquet", index=False)
        _write(directory / "artifact_identity.json", {"identity": identity, "selected_trees": details["selected_trees"],
            "sha256": {name: _sha(directory / name) for name in ("refit.cbm", "extra_trees.joblib", "outer_features.parquet", "predictions.parquet")}})
        environment = dict(os.environ, PYTHONPATH=str(out / "source"))
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        reload = subprocess.run([sys.executable, "-m", "pitwall_bench.rolling_backtest", "verify-fold", "--fold", str(directory)],
            env=environment, capture_output=True, text=True, timeout=120, creationflags=flags)
        if reload.returncode:
            raise RuntimeError(f"Fresh CPU reload failed: {reload.stderr}")
        summary, per_race = summarize_block(saved, cfg.bootstrap_repetitions, 571 + fold["fold"])
        summary.update(fold=fold, fit_details=details, reload=json.loads((directory / "cpu_reload_verification.json").read_text()))
        verify_seal(protocol_path, expected_protocol_sha256, protocol, allow_mechanics)
        _write(directory / "report.json", summary)
        results.append(summary); predictions_all.append(saved)
        race_metrics.extend({"fold": fold["fold"], **row} for row in per_race)
        print(json.dumps({"phase": "fold_complete", "fold": fold["fold"], "trees": details["selected_trees"], "metrics": summary["metrics"]}), flush=True)
    combined = pd.concat(predictions_all, ignore_index=True)
    if combined.row_id.duplicated().any():
        raise ValueError("Outer blocks overlap")
    combined.to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame(race_metrics).to_csv(out / "per_race_metrics.csv", index=False)
    pooled, _ = summarize_block(combined, cfg.bootstrap_repetitions, 574)
    verify_seal(protocol_path, expected_protocol_sha256, protocol, allow_mechanics)
    report = {"method_version": METHOD_VERSION, "role": protocol["role"], "selection_caveat": protocol["selection_caveat"],
        "config": asdict(cfg), "source_sha256": protocol["source_sha256"], "dataset_sha256": protocol["dataset_sha256"],
        "protocol_sha256": expected_protocol_sha256, "folds": results, "pooled": pooled,
        "outer_rows": len(combined), "outer_races": int(combined.session_key.nunique()),
        "original_models_unchanged": True, "original_validation_calibration_test_observations_constructed": False,
        "intervals": "Metric uncertainty only; no forecast interval or causal pit-plan inference", "elapsed_seconds": time.perf_counter() - started,
        "process_memory": process_memory(),
        "resource_note": "CPU process peak includes imports/cache/fits. CatBoost gpu_ram_part=.30 is a library allocation setting, not an independently measured exclusive VRAM peak."}
    _write(out / "report.json", report)
    artifacts = {str(path.relative_to(out)).replace("\\", "/"): _sha(path) for path in out.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.name not in {"run_state.json", "sha256_manifest.json"}}
    verify_seal(protocol_path, expected_protocol_sha256, protocol, allow_mechanics)
    _write(out / "sha256_manifest.json", artifacts)
    process.update(phase="terminal", elapsed_seconds=report["elapsed_seconds"])
    _write(out / "run_state.json", process)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--data", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--device", choices=["CPU", "GPU"], default="GPU")
    run = commands.add_parser("run")
    run.add_argument("--protocol", type=Path, required=True)
    run.add_argument("--expected-protocol-sha256", required=True)
    verify = commands.add_parser("verify-fold")
    verify.add_argument("--fold", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze_protocol(args.data, args.output, RollingConfig(device=args.device))
        print(json.dumps({"protocol": str(args.output / "protocol.json"), "protocol_sha256": _sha(args.output / "protocol.json"), "preparation_elapsed_seconds": result["preparation_elapsed_seconds"]}), flush=True)
    elif args.command == "run":
        report = run_backtest(args.protocol, args.expected_protocol_sha256)
        print(json.dumps({"outer_rows": report["outer_rows"], "outer_races": report["outer_races"], "pooled": report["pooled"]["metrics"]}, indent=2), flush=True)
    else:
        print(json.dumps(verify_fold_cpu(args.fold)), flush=True)


if __name__ == "__main__":
    main()
