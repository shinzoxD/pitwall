"""Exclusive final-evaluation locks and explicit compatible direct evaluation.

Creating a real protocol is a separate selection-freeze action. Validation
parity may be audited beforehand. Only a verified concrete lock permits this
module to load final-test quantities; no training or split remapping occurs.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath

import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from . import analysis, direct_horizon, forecast, inference, learned_rollout, pace_artifacts, point_features
from .forecast import FEATURES, assign_splits

PROTOCOL_VERSION = "heldout_protocol_v1"


@dataclass(frozen=True)
class FinalEvaluationConfig:
    horizons: tuple[int, ...] = (1, 3, 5, 10)
    bootstrap_repetitions: int = 2000
    bootstrap_seed: int = 571

    def __post_init__(self):
        if (not self.horizons or any(type(h) is not int or not 1 <= h <= 10 for h in self.horizons)
                or tuple(sorted(set(self.horizons))) != tuple(self.horizons)):
            raise ValueError("Use increasing unique integer horizons from one to ten")
        if type(self.bootstrap_repetitions) is not int or self.bootstrap_repetitions < 100:
            raise ValueError("At least 100 integer bootstrap repetitions required")
        if type(self.bootstrap_seed) is not int or self.bootstrap_seed<0:
            raise ValueError("Bootstrap seed must be a nonnegative integer")


@dataclass(frozen=True)
class ProtocolHandle:
    root: Path
    protocol_relative_path: str
    expected_sha256: str


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _path(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or candidate.drive or PureWindowsPath(relative).drive or ".." in candidate.parts:
        raise ValueError("Protocol paths must be root-relative without parent traversal")
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Protocol path escapes its portable workspace root")
    return resolved


def _relative(root: Path, path: Path) -> str:
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Evaluator source must be inside the portable workspace")
    return resolved.relative_to(root.resolve()).as_posix()


def _write_exclusive(path: Path, value: dict) -> str:
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
    return hashlib.sha256(payload).hexdigest()


def _versions() -> dict:
    versions={"python": sys.version.split()[0], **{name: importlib.metadata.version(name)
        for name in ["numpy", "pandas", "scikit-learn", "joblib", "torch"]}}
    try:
        versions["catboost"]=importlib.metadata.version("catboost")
    except importlib.metadata.PackageNotFoundError:
        versions["catboost"]=None
    return versions


def _evaluation_sources(root: Path) -> dict[str, str]:
    from . import boosting, ensemble, neural
    paths = [Path(__file__), *[Path(module.__file__) for module in [analysis, direct_horizon, forecast,
        inference, learned_rollout, pace_artifacts, point_features, ensemble, neural, boosting]]]
    return {_relative(root, path): _sha(path) for path in paths}


def _direct_inputs(root: Path, data_relative: str, direct_relative: str) -> tuple[dict, dict[str, str]]:
    data, directory = _path(root, data_relative), _path(root, direct_relative)
    metadata = _json(directory / "metrics.json")
    if _sha(data) != metadata["dataset_sha256"]:
        raise ValueError("Direct fitted dataset differs")
    files = [directory / name for name in ["metrics.json", "direct_bundle.joblib", "examples.parquet", "validation_predictions.parquet"]]
    for filename, key in [("direct_bundle.joblib", "model_sha256"), ("examples.parquet", "examples_sha256"),
                          ("validation_predictions.parquet", "validation_predictions_sha256")]:
        if _sha(directory / filename) != metadata[key]:
            raise ValueError(f"Direct fitted artifact changed: {filename}")
    for filename, expected in metadata["source_sha256"].items():
        if Path(filename).name != filename:
            raise ValueError("Unsafe fitted source filename")
        source = directory / "source/pitwall_bench" / filename
        if _sha(source) != expected:
            raise ValueError("Fitted direct source snapshot changed")
        files.append(source)
    if metadata["source_sha256"]["forecast.py"] != _sha(Path(forecast.__file__)):
        raise ValueError("Compatible evaluator requires identical fitted forecast features")
    return metadata, {_relative(root, path): _sha(path) for path in files}


def _load_compatible_direct(root: Path, data_relative: str, direct_relative: str) -> dict:
    """Explicit compatibility route; the legacy frozen-source loader is unchanged.

    The protocol records both the original fitted source and this evaluator's
    actual sources. Full validation parity is required before final use.
    """
    metadata, _ = _direct_inputs(root, data_relative, direct_relative)
    bundle = joblib.load(_path(root, direct_relative) / "direct_bundle.joblib")
    if (bundle.get("features") != direct_horizon.DIRECT_FEATURES
            or bundle.get("method_version") != direct_horizon.METHOD_VERSION
            or list(bundle.get("horizons", [])) != metadata["config"]["horizons"]):
        raise ValueError("Direct inference-compatible model contract differs")
    return bundle


def _point_inputs(root: Path, point_relative: str) -> tuple[dict,dict[str,str],str]:
    directory=_path(root,point_relative)
    metadata=_json(directory/"metrics.json")
    if metadata.get("kind")=="native_catboost_pace":
        from .boosting import BoostedPacePredictor
        BoostedPacePredictor.from_directory(directory)
        model=directory/"point_model.cbm"
        kind="native_catboost_pace"
    else:
        inference.PacePredictor.from_directory(directory)
        model=directory/"pace_bundle.joblib"
        kind="pace_bundle"
    return metadata,{_relative(root,path):_sha(path) for path in [directory/"metrics.json",model]},kind


def _catalog(data: Path) -> pd.DataFrame:
    return pd.read_parquet(data, columns=["session_key", "session_date"]).drop_duplicates()


def _partition_raw(data: Path, partition: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    catalog = _catalog(data)
    assigned = assign_splits(catalog, catalog)
    keys = assigned.loc[assigned.split.eq(partition), "session_key"].tolist()
    return pd.read_parquet(data, filters=[("session_key", "in", keys)]), catalog


def _window_examples(raw: pd.DataFrame, catalog: pd.DataFrame, partition: str,
                     horizons: tuple[int, ...]) -> tuple[pd.DataFrame, dict]:
    """Same estimand/order as the trusted builder, without modifying its refusal.

    Private helper: final raw quantities are loaded only by the lock-gated API.
    Catalog membership is checked before any label/feature construction.
    """
    assignment = assign_splits(catalog, catalog)
    mapping = assignment.set_index("session_key")["split"].to_dict()
    if set(raw.session_key) - {key for key, value in mapping.items() if value == partition}:
        raise ValueError("Window data includes sessions outside the requested fixed partition")
    selected = raw.copy(deep=True)
    selected["driver_number"] = pd.to_numeric(selected.driver_number, errors="raise").astype(int)
    selected["lap_number"] = pd.to_numeric(selected.lap_number, errors="raise").astype(int)
    if selected.duplicated(["session_key", "driver_number", "lap_number"]).any():
        raise ValueError("Duplicate source identities")
    features = forecast.build_features(selected)
    lookup = {}
    for row in selected.to_dict("records"):
        row["_clean_label"] = forecast._clean(row)
        lookup.setdefault((int(row["session_key"]), int(row["driver_number"])), {})[int(row["lap_number"])] = row
    counts = {str(h): {"candidate_origins": len(features), "eligible_windows": 0, "missing_laps": 0,
        "target_quality": 0, "stint_or_compound_change": 0, "tyre_age_discontinuity": 0, "invalid_labels": 0} for h in horizons}
    records = []
    for current in features.to_dict("records"):
        session, driver, start = int(current["session_key"]), int(current["driver_number"]), int(current["lap_number"])
        source = lookup[(session, driver)]
        future = [source.get(start+offset) for offset in range(max(horizons))]
        base = float(current["prior_clean_median_5"])
        for horizon in horizons:
            counter, window = counts[str(horizon)], future[:horizon]
            reason = None
            if any(row is None for row in window):
                reason = "missing_laps"
            elif not all(row["_clean_label"] for row in window):
                reason = "target_quality"
            elif any(row["compound"] != current["compound"] or row["stint_number"] != window[0]["stint_number"] for row in window):
                reason = "stint_or_compound_change"
            else:
                ages = np.asarray([row["tyre_age"] for row in window], dtype=float)
                if not np.isfinite(ages).all() or not np.allclose(ages, ages[0]+np.arange(horizon), atol=1e-8, rtol=0):
                    reason = "tyre_age_discontinuity"
            if reason is not None:
                counter[reason] += 1
                continue
            labels = np.asarray([row["lap_duration"] for row in window], dtype=float)
            if not np.isfinite(labels).all() or not np.isfinite(base):
                counter["invalid_labels"] += 1
                continue
            record = {name: current[name] for name in FEATURES}
            record.update(horizon=horizon, origin_row_id=current["row_id"], session_key=session,
                driver_number=str(driver), start_lap=start, session_date=current["session_date"],
                prediction_time=current["prediction_time"], split=partition,
                target_terminal_lap_time_s=float(labels[-1]), target_average_pace_s=float(labels.mean()),
                target_cumulative_time_s=float(labels.sum()), terminal_delta_s=float(labels[-1]-base), average_delta_s=float(labels.mean()-base))
            records.append(record)
            counter["eligible_windows"] += 1
    if not records:
        raise ValueError("No eligible conditional windows")
    result = pd.DataFrame(records).sort_values(["session_date", "session_key", "driver_number", "start_lap", "horizon"]).reset_index(drop=True)
    return result, counts


def _validation_parity_result(root: Path, data_relative: str, direct_relative: str) -> dict:
    root = Path(root).resolve()
    metadata, bindings = _direct_inputs(root, data_relative, direct_relative)
    evaluator_sources = _evaluation_sources(root)
    horizons = tuple(metadata["config"]["horizons"])
    raw, catalog = _partition_raw(_path(root, data_relative), "validation")
    rebuilt, coverage = _window_examples(raw, catalog, "validation", horizons)
    original = pd.read_parquet(_path(root, direct_relative)/"examples.parquet", filters=[("split", "==", "validation")])
    original = original.sort_values(["session_date", "session_key", "driver_number", "start_lap", "horizon"]).reset_index(drop=True)
    if set(original.columns) != set(rebuilt.columns):
        raise ValueError("Validation parity column contract differs")
    assert_frame_equal(rebuilt[original.columns], original, check_dtype=False, check_exact=False, atol=1e-10, rtol=0)
    if coverage != metadata["coverage"]["validation"]:
        raise ValueError("Validation coverage/exclusion parity failed")
    bundle = _load_compatible_direct(root, data_relative, direct_relative)
    prediction = direct_horizon.predict_direct(bundle, rebuilt)
    trusted = pd.read_parquet(_path(root, direct_relative)/"validation_predictions.parquet")
    keys = ["origin_row_id", "horizon"]
    predicted = rebuilt[keys].join(prediction)
    joined = predicted.merge(trusted[keys+list(prediction.columns)], on=keys, how="outer", suffixes=("", "_trusted"), validate="one_to_one", indicator=True)
    if not joined._merge.eq("both").all():
        raise ValueError("Validation prediction identities differ")
    maximum = max(float(np.abs(joined[column]-joined[column+"_trusted"]).max()) for column in prediction.columns)
    if maximum > 1e-9:
        raise ValueError("Validation inference compatibility failed")
    result = {"protocol_version": PROTOCOL_VERSION, "scope": "ALL validation windows only; no heldout prediction",
        "dataset_sha256": metadata["dataset_sha256"], "direct_model_sha256": metadata["model_sha256"],
        "direct_fitted_source_sha256": metadata["source_sha256"], "evaluator_sources": evaluator_sources,
        "direct_input_bindings": bindings, "horizons": list(horizons), "validation_windows": len(rebuilt),
        "all_features_labels_and_identities_match": True, "all_coverage_exclusions_match": True,
        "all_predictions_match": True, "prediction_max_abs_s": maximum, "coverage": coverage}
    if _evaluation_sources(root) != evaluator_sources or _direct_inputs(root, data_relative, direct_relative)[1] != bindings:
        raise ValueError("Parity inputs/source changed during auditing")
    return result


def audit_validation_parity(root: str | Path, data_relative: str, direct_relative: str,
                            output_relative: str) -> dict:
    """Audit all trusted validation windows, never calibration/test quantities."""
    root = Path(root).resolve()
    result = _validation_parity_result(root,data_relative,direct_relative)
    _write_exclusive(_path(root, output_relative),result)
    return result


def freeze_protocol(root: str | Path, protocol_relative: str, data_relative: str,
                    point_relative: str, direct_relative: str, parity_relative: str,
                    results_relative: str, config: FinalEvaluationConfig | None = None) -> ProtocolHandle:
    """Freeze concrete selections exclusively. Does not score heldout labels."""
    root, cfg = Path(root).resolve(), config or FinalEvaluationConfig()
    if _path(root,protocol_relative).exists():
        raise FileExistsError("Immutable final protocol already exists")
    metadata, bindings = _direct_inputs(root, data_relative, direct_relative)
    proof = _json(_path(root, parity_relative))
    sources = _evaluation_sources(root)
    if (proof.get("evaluator_sources") != sources or proof.get("direct_input_bindings") != bindings
            or proof.get("dataset_sha256") != metadata["dataset_sha256"]
            or proof.get("horizons") != metadata["config"]["horizons"]
            or not all(proof.get(flag) is True for flag in ["all_features_labels_and_identities_match", "all_coverage_exclusions_match", "all_predictions_match"])):
        raise ValueError("A current complete validation parity proof is required")
    # Do not let a handwritten or incomplete all-true JSON replace the audit.
    fresh_proof = _validation_parity_result(root,data_relative,direct_relative)
    for key in ["validation_windows","coverage","direct_model_sha256","direct_fitted_source_sha256"]:
        if proof.get(key) != fresh_proof[key]:
            raise ValueError("Stored validation parity proof is incomplete or stale")
    if not np.isfinite(proof.get("prediction_max_abs_s",np.nan)) or proof["prediction_max_abs_s"]>1e-9:
        raise ValueError("Stored validation prediction parity failed")
    if not set(cfg.horizons) <= set(proof["horizons"]):
        raise ValueError("Final horizons exceed the proven fitted contract")
    point_directory = _path(root, point_relative)
    point_metadata,point_bindings,point_kind = _point_inputs(root,point_relative)
    if point_metadata["dataset_sha256"] != metadata["dataset_sha256"]:
        raise ValueError("Point and direct dataset identities differ")
    if any((point_directory/name).exists() for name in ["test_evaluation.json","test_predictions.parquet","heldout_access.json"]):
        raise ValueError("Point final test was already scored before this freeze")
    if (_path(root,direct_relative)/"heldout_access.json").exists():
        raise ValueError("Direct heldout quantities were already accessed before this freeze")
    if not point_metadata.get("test_status", "").startswith("locked"):
        raise ValueError("Point selection must be frozen before test evaluation")
    if not metadata.get("test_status", "").startswith("locked"):
        raise ValueError("Direct selection must be frozen before test evaluation")
    bindings.update(point_bindings)
    for path in [_path(root, data_relative), _path(root, parity_relative)]:
        bindings[_relative(root,path)] = _sha(path)
    if _path(root,results_relative).exists():
        raise FileExistsError("Final results destination must be new before protocol freeze")
    document = {"protocol_version": PROTOCOL_VERSION, "data": data_relative, "point_directory": point_relative,
        "direct_directory": direct_relative, "validation_parity": parity_relative, "results_directory": results_relative,
        "config": asdict(cfg), "input_bindings": bindings, "evaluator_sources": sources, "versions": _versions(),
        "point_artifact_kind":point_kind,"point_selected_model": point_metadata["selected_model"], "direct_selected_models": metadata["selected"],
        "point_fitted_source_sha256":point_metadata.get("source_sha256",{
            "forecast.py":point_metadata.get("forecast_source_sha256"),**point_metadata.get("dependency_source_sha256",{})}),
        "direct_fitted_source_sha256": metadata["source_sha256"],
        "source_policy": "Fitted direct source is verified separately; new inference compatibility proven over ALL validation windows.",
        "partition_policy": "Original full raw chronological catalog; test only; no split remapping or model updates.",
        "direct_interval_policy": "No multihorizon or cumulative prediction interval; race bootstrap describes metric variability only.",
        "point_interval_policy":("Point-only native model; no interval fields or coverage claims." if point_kind=="native_catboost_pace"
            else "Existing one-step tree quantile/calibration provider only; no neural-disagreement uncertainty.")}
    digest = _write_exclusive(_path(root,protocol_relative),document)
    return ProtocolHandle(root,protocol_relative,digest)


def verify_protocol(handle: ProtocolHandle) -> dict:
    root = Path(handle.root).resolve()
    path = _path(root,handle.protocol_relative_path)
    if _sha(path) != handle.expected_sha256:
        raise ValueError("Immutable protocol checksum changed")
    document = _json(path)
    if document["protocol_version"] != PROTOCOL_VERSION:
        raise ValueError("Unknown protocol version")
    if document["evaluator_sources"] != _evaluation_sources(root) or document["versions"] != _versions():
        raise ValueError("Locked evaluator source/runtime changed")
    for relative, expected in document["input_bindings"].items():
        if _sha(_path(root,relative)) != expected:
            raise ValueError(f"Locked input changed: {relative}")
    for field in ["data", "point_directory", "direct_directory", "validation_parity", "results_directory"]:
        _path(root,document[field])
    try:
        config=FinalEvaluationConfig(**{**document["config"],"horizons":tuple(document["config"]["horizons"])})
    except (TypeError,KeyError) as error:
        raise ValueError("Invalid locked evaluation configuration") from error
    direct_metadata,expected_bindings=_direct_inputs(root,document["data"],document["direct_directory"])
    point_directory=_path(root,document["point_directory"])
    point_metadata,point_bindings,point_kind=_point_inputs(root,document["point_directory"])
    expected_bindings.update(point_bindings)
    for path in [_path(root,document["data"]),_path(root,document["validation_parity"])]:
        expected_bindings[_relative(root,path)]=_sha(path)
    if document["input_bindings"] != expected_bindings:
        raise ValueError("Locked input binding declaration is incomplete or inconsistent")
    proof=_json(_path(root,document["validation_parity"]))
    if (proof.get("validation_windows") != direct_metadata["validation_rows"]
            or proof.get("coverage") != direct_metadata["coverage"]["validation"]
            or proof.get("evaluator_sources") != document["evaluator_sources"]
            or proof.get("direct_model_sha256") != direct_metadata["model_sha256"]
            or not all(proof.get(flag) is True for flag in ["all_features_labels_and_identities_match","all_coverage_exclusions_match","all_predictions_match"])):
        raise ValueError("Locked full-validation parity proof is invalid")
    if (document["point_selected_model"] != point_metadata["selected_model"]
            or document["point_artifact_kind"] != point_kind
            or document["point_fitted_source_sha256"] != point_metadata.get("source_sha256",{
                "forecast.py":point_metadata.get("forecast_source_sha256"),**point_metadata.get("dependency_source_sha256",{})})
            or document["direct_selected_models"] != direct_metadata["selected"]
            or document["direct_fitted_source_sha256"] != direct_metadata["source_sha256"]
            or not set(config.horizons)<=set(proof["horizons"])):
        raise ValueError("Locked concrete model selections differ")
    return document


def build_locked_test_windows(handle: ProtocolHandle) -> tuple[pd.DataFrame, dict]:
    document = verify_protocol(handle)
    cached=_cached(handle,document,"direct")
    _record_access(handle,document,"direct",create=cached is None)
    raw,catalog = _partition_raw(_path(Path(handle.root),document["data"]),"test")
    return _window_examples(raw,catalog,"test",tuple(document["config"]["horizons"]))


def _record_access(handle: ProtocolHandle,document:dict,kind:str,create:bool=True) -> None:
    directory=_path(Path(handle.root),document[f"{kind}_directory"])
    marker=directory/"heldout_access.json"
    expected={"protocol_sha256":handle.expected_sha256,"kind":kind}
    if marker.exists():
        if _json(marker)!=expected:
            raise ValueError("Heldout artifact was accessed under another protocol")
    else:
        if not create:
            raise ValueError("Cached heldout access marker is missing")
        _write_exclusive(marker,expected)


def _receipt_paths(handle:ProtocolHandle,document:dict,kind:str) -> list[Path]:
    root=Path(handle.root)
    directory=_path(root,document["results_directory"])
    model_directory=_path(root,document[f"{kind}_directory"])
    paths=[directory/f"{kind}_evaluation.json",directory/f"{kind}_predictions.parquet",model_directory/"heldout_access.json"]
    if kind=="point" and document["point_artifact_kind"]=="pace_bundle":
        paths.extend([model_directory/"test_evaluation.json",model_directory/"test_predictions.parquet"])
    return paths


def _cached(handle: ProtocolHandle, document: dict, kind: str) -> dict | None:
    directory = _path(Path(handle.root),document["results_directory"])
    receipt_path = directory/f"{kind}_receipt.json"
    if not receipt_path.exists():
        # A marker alone permits retry under the same lock. Any unsealed
        # output, including a legacy output, requires explicit recovery and
        # must not trigger another read/scoring of heldout quantities.
        outputs=[path for path in _receipt_paths(handle,document,kind) if path.name!="heldout_access.json"]
        if any(path.exists() for path in outputs):
            raise ValueError("Incomplete unsealed final outputs; fresh heldout read is blocked")
        return None
    _record_access(handle,document,kind,create=False)
    receipt = _json(receipt_path)
    if receipt.get("protocol_sha256") != handle.expected_sha256:
        raise ValueError("Cached final result belongs to a different protocol")
    expected = {_relative(Path(handle.root),path) for path in _receipt_paths(handle,document,kind)}
    if set(receipt.get("files",{})) != expected:
        raise ValueError("Cached final artifact manifest is incomplete")
    for relative, expected in receipt["files"].items():
        if _sha(_path(Path(handle.root),relative)) != expected:
            raise ValueError("Cached final result artifact changed")
    result = _json(directory/f"{kind}_evaluation.json")
    if result.get("protocol_sha256") != handle.expected_sha256:
        raise ValueError("Cached final result protocol binding changed")
    return result


def _seal_result(handle: ProtocolHandle, document: dict, kind: str, result: dict, predictions: pd.DataFrame) -> dict:
    directory = _path(Path(handle.root),document["results_directory"])
    directory.mkdir(parents=True,exist_ok=True)
    result = {**result,"protocol_sha256":handle.expected_sha256}
    result_path = directory/f"{kind}_evaluation.json"
    _write_exclusive(result_path,result)
    path = directory/f"{kind}_predictions.parquet"
    if path.exists():
        raise FileExistsError("Final prediction artifact already exists without a receipt")
    predictions.to_parquet(path,index=False)
    verify_protocol(handle)
    _record_access(handle,document,kind,create=False)
    files={_relative(Path(handle.root),path):_sha(path) for path in _receipt_paths(handle,document,kind)}
    _write_exclusive(directory/f"{kind}_receipt.json",{"protocol_sha256":handle.expected_sha256,"files":files})
    return result


def evaluate_point_final(handle: ProtocolHandle) -> dict:
    document = verify_protocol(handle)
    cached = _cached(handle,document,"point")
    if cached is not None:
        return cached
    _record_access(handle,document,"point")
    legacy=None
    if document["point_artifact_kind"]=="native_catboost_pace":
        from .boosting import BoostedPacePredictor
        predictor=BoostedPacePredictor.from_directory(_path(Path(handle.root),document["point_directory"]))
    else:
        legacy=inference.evaluate_verified_model(_path(Path(handle.root),document["data"]),
                                                 _path(Path(handle.root),document["point_directory"]))
        predictor=inference.PacePredictor.from_directory(_path(Path(handle.root),document["point_directory"]))
    raw,_=_partition_raw(_path(Path(handle.root),document["data"]),"test")
    features=forecast.build_features(raw)
    eligible=features.loc[features.target_eligible].copy()
    target=eligible.target_lap_time.to_numpy(float)
    if document["point_artifact_kind"]=="native_catboost_pace":
        point=predictor.predict_features(eligible)
        saved=eligible[["row_id","session_key","driver_number","lap_number","target_lap_time","prior_clean_median_5","prior_clean_last"]].copy()
        saved["prediction"]=point
    else:
        point,lower,upper=forecast.predict_bundle(predictor.bundle,eligible)
        directory=_path(Path(handle.root),document["point_directory"])
        legacy_table=pd.read_parquet(directory/"test_predictions.parquet")
        expected=eligible[["row_id","session_key","driver_number","lap_number","target_lap_time",
                           "prior_clean_median_5","prior_clean_last"]].copy()
        expected["prediction"],expected["lower_90"],expected["upper_90"]=point,lower,upper
        baseline=predictor.bundle.get("best_baseline")
        base=eligible.prior_clean_median_5.to_numpy(float)
        expected["best_baseline_prediction"]=base if baseline is None else base+baseline.predict(eligible[FEATURES])
        columns=[column for column in expected if column!="prior_clean_last"]
        if not set(columns)<=set(legacy_table):
            raise ValueError("Legacy point output columns are incomplete")
        joined=expected[columns].merge(legacy_table[columns],on="row_id",how="outer",suffixes=("","_legacy"),validate="one_to_one",indicator=True)
        if not joined._merge.eq("both").all():
            raise ValueError("Legacy point output identities differ")
        for column in columns[1:]:
            actual=pd.to_numeric(joined[column+"_legacy"],errors="coerce").to_numpy(float)
            verified=pd.to_numeric(joined[column],errors="coerce").to_numpy(float)
            tolerance=0. if column in {"session_key","driver_number","lap_number"} else 1e-6
            if not np.isfinite(actual).all() or not np.allclose(verified,actual,atol=tolerance,rtol=0):
                raise ValueError("Legacy point output predictions/targets/intervals differ")
        fresh_metrics=forecast.metrics(target,point)
        if any(abs(legacy[key]-value)>1e-8 for key,value in fresh_metrics.items()):
            raise ValueError("Legacy point summary differs from verified predictions")
        interval_metrics={"interval_coverage":float(np.mean((target>=lower)&(target<=upper))),
                          "mean_interval_width_s":float(np.mean(upper-lower))}
        if any(abs(legacy[key]-value)>1e-9 for key,value in interval_metrics.items()):
            raise ValueError("Legacy point interval summary differs from verified bounds")
        if _json(directory/"test_evaluation.json")!=legacy:
            raise ValueError("Legacy point summary file differs from guarded evaluation")
        # Never use legacy metadata to define bootstrap groups or copied output
        # identities, even after checking it against canonical eligible rows.
        saved=expected
    result={**(legacy or {}),**forecast.metrics(target,point),"evaluation":"locked full final-test one-step point forecasts",
        "dataset_sha256":predictor.metadata["dataset_sha256"],"model_sha256":predictor.metadata["model_sha256"],
        "selected_model":predictor.metadata["selected_model"],"coverage":{"recorded_laps":len(raw),
            "candidate_origins":len(features),"eligible_targets":len(eligible),
            "missing_start_or_insufficient_history":len(raw)-len(features),"target_quality_exclusions":len(features)-len(eligible)},
        "point_fitted_source_sha256":document["point_fitted_source_sha256"],"compatible_evaluator_sources":document["evaluator_sources"],
        "baselines":{},"paired_vs_true_last_clean":None,"interval_scope":document["point_interval_policy"]}
    for name,values in {"true_last_clean":eligible.prior_clean_last.to_numpy(float),
                        "median5":eligible.prior_clean_median_5.to_numpy(float),
                        "median3":eligible.prior_clean_median_3.to_numpy(float),
                        "aligned_drift":eligible.prior_clean_median_5.to_numpy(float)+forecast.CausalBaselineResidual("drift").predict(eligible[FEATURES])}.items():
        result["baselines"][name]=forecast.metrics(target,values)
    if eligible.session_key.nunique()>=2:
        result["paired_vs_true_last_clean"]=analysis.paired_race_bootstrap(saved.assign(prior_clean_median_5=saved.prior_clean_last),
            repetitions=document["config"]["bootstrap_repetitions"],seed=document["config"]["bootstrap_seed"])
    return _seal_result(handle,document,"point",result,saved)


def evaluate_direct_final(handle: ProtocolHandle) -> dict:
    document = verify_protocol(handle)
    cached = _cached(handle,document,"direct")
    if cached is not None:
        return cached
    _record_access(handle,document,"direct")
    examples,coverage = build_locked_test_windows(handle)
    bundle = _load_compatible_direct(Path(handle.root),document["data"],document["direct_directory"])
    predicted = direct_horizon.predict_direct(bundle,examples)
    saved = examples[["origin_row_id","session_key","driver_number","start_lap","horizon",
        "target_terminal_lap_time_s","target_cumulative_time_s"]].join(predicted)
    horizons = {}
    for horizon,group in examples.groupby("horizon"):
        point = predicted.loc[group.index]
        baselines = {"true_last_clean":(group.prior_clean_last.to_numpy(float),horizon*group.prior_clean_last.to_numpy(float)),
            "median5":(point.frozen_terminal_s.to_numpy(),point.frozen_cumulative_s.to_numpy()),
            "median3":(group.prior_clean_median_3.to_numpy(float),horizon*group.prior_clean_median_3.to_numpy(float)),
            "aligned_drift":(point.aligned_drift_terminal_s.to_numpy(),point.aligned_drift_cumulative_s.to_numpy())}
        item = {"windows":len(group),"races":int(group.session_key.nunique()),"baselines":{},"paired_vs_true_last_clean":{}}
        for label,target_column,prediction_column,index in [
            ("terminal","target_terminal_lap_time_s","predicted_terminal_lap_time_s",0),
            ("cumulative","target_cumulative_time_s","predicted_cumulative_time_s",1)]:
            target,prediction = group[target_column].to_numpy(float),point[prediction_column].to_numpy(float)
            item[label] = forecast.metrics(target,prediction)
            for name,values in baselines.items():
                item["baselines"].setdefault(name,{})[label] = forecast.metrics(target,values[index])
            if group.session_key.nunique()>=2:
                bootstrap = pd.DataFrame({"session_key":group.session_key,"target_lap_time":target,
                    "prediction":prediction,"prior_clean_median_5":baselines["true_last_clean"][index]})
                item["paired_vs_true_last_clean"][label] = analysis.paired_race_bootstrap(bootstrap,
                    repetitions=document["config"]["bootstrap_repetitions"],seed=document["config"]["bootstrap_seed"]+int(horizon))
        horizons[str(int(horizon))] = item
    result = {"evaluation":"locked full final-test conditional continuation windows","horizons":horizons,
        "dataset_sha256":_sha(_path(Path(handle.root),document["data"])),
        "model_sha256":_sha(_path(Path(handle.root),document["direct_directory"])/"direct_bundle.joblib"),
        "coverage":coverage,"direct_fitted_source_sha256":document["direct_fitted_source_sha256"],
        "compatible_evaluator_sources":document["evaluator_sources"],"interval_scope":document["direct_interval_policy"],
        "limitations":["Retrospectively clean unchanged-stint continuation does not identify a causal pit effect.",
            "Overlapping windows are clustered by race; few race groups limit uncertainty estimates."]}
    return _seal_result(handle,document,"direct",result,saved)
