"""Lock-gated point evaluation on a separately reserved later-season corpus.

The original seventy-race catalog is never repartitioned. Release QA is a data
readiness condition; concrete model/source/protocol freezing is still required.
No fitting, model selection, direct-window construction or network access occurs.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import analysis, forecast, heldout_protocol, predictors
from .heldout_protocol import ProtocolHandle, _path, _relative, _sha, _write_exclusive

VERSION = "external_temporal_point_v1"


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sources(root: Path) -> dict:
    paths = {**heldout_protocol._evaluation_sources(root)}
    for module in [predictors]:
        path = Path(module.__file__)
        paths[_relative(root,path)] = _sha(path)
    paths[_relative(root,Path(__file__))] = _sha(Path(__file__))
    return paths


def _release(root: Path, relative: str) -> tuple[dict,dict]:
    path = _path(root,relative)
    release = _json(path)
    if (release.get("dataset_role") != "external_temporal_test_reserved"
            or release.get("ready_for_training") is not False
            or release.get("qa_passed") is not True
            or release.get("ready_for_external_evaluation") is not True
            or release.get("external_evaluation_requires_frozen_protocol") is not True
            or release.get("minimum_age_hours") != 48):
        raise ValueError("External release is not QA-ready under the reserved-data contract")
    pairs = [("normalized_dataset_path","dataset_sha256"),
        ("full_selected_catalog_path","full_selected_catalog_sha256"),
        ("parser_manifest_path","parser_manifest_sha256"),
        ("raw_source_manifest_path","raw_source_manifest_sha256"),
        ("qa_report_path","qa_report_sha256")]
    bindings = {relative:_sha(path)}
    for name,hash_name in pairs:
        target = _path(root,release[name])
        if _sha(target) != release[hash_name]:
            raise ValueError(f"External release input changed: {name}")
        bindings[release[name]] = release[hash_name]
    qa = _json(_path(root,release["qa_report_path"]))
    if qa.get("qa_passed") is not True or qa.get("hard_violations") != []:
        raise ValueError("External release contradicts its QA report")
    # This is metadata-only. Target-bearing observations are loaded after access
    # markers have been durably recorded under the concrete protocol.
    catalog = _json(_path(root,release["full_selected_catalog_path"]))
    if not isinstance(catalog,list) or not catalog:
        raise ValueError("Frozen external selected catalog must be a nonempty list")
    keys = [int(item["session_key"]) for item in catalog]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate external selected session identity")
    cutoff = pd.Timestamp(release["eligibility_cutoff_utc"])
    reference = pd.Timestamp(release["frozen_metadata_reference_utc"])
    ends = [pd.Timestamp(row["date_end"]) for row in catalog]
    starts = [pd.Timestamp(row["date_start"]) for row in catalog]
    if (pd.isna(cutoff) or pd.isna(reference) or cutoff.tzinfo is None or reference.tzinfo is None
            or reference > pd.Timestamp.now(tz="UTC")
            or cutoff > reference-pd.Timedelta(hours=48)
            or any(pd.isna(end) or end.tzinfo is None or end >= cutoff for end in ends)
            or any(pd.isna(start) or start.tzinfo is None or start >= end for start,end in zip(starts,ends))
            or any(row.get("session_name") != "Race" or row.get("is_cancelled") is not False
                   or row.get("year") != start.year for row,start in zip(catalog,starts))):
        raise ValueError("External selected session exceeds its frozen 48-hour cutoff")
    return release,bindings


def _catalog_dates(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path,columns=["session_key","session_date"]).drop_duplicates()


def _bindings(root: Path, original: str, release_relative: str, models: dict[str,str]):
    release,bindings = _release(root,release_relative)
    original_hash = _sha(_path(root,original))
    if release["dataset_sha256"] == original_hash:
        raise ValueError("External and fitted corpora must be distinct")
    original_catalog = _catalog_dates(_path(root,original))
    external_catalog = _catalog_dates(_path(root,release["normalized_dataset_path"]))
    original_dates = pd.to_datetime(original_catalog.session_date,utc=True,errors="coerce")
    external_dates = pd.to_datetime(external_catalog.session_date,utc=True,errors="coerce")
    selected = _json(_path(root,release["full_selected_catalog_path"]))
    selected_keys = {int(row["session_key"]) for row in selected}
    if (external_dates.empty or external_dates.isna().any() or original_dates.isna().any()
            or external_dates.min() <= original_dates.max()
            or external_dates.max() > pd.Timestamp(release["eligibility_cutoff_utc"])
            or set(external_catalog.session_key) != selected_keys
            or set(external_catalog.session_key) & set(original_catalog.session_key)):
        raise ValueError("External observations must follow and be disjoint from the original catalog")
    expected_dates = {int(row["session_key"]):pd.Timestamp(row["date_start"]) for row in selected}
    if (external_catalog.session_key.duplicated().any()
            or any(pd.isna(value) or value.tzinfo is None for value in expected_dates.values())
            or any(pd.Timestamp(row.session_date) != expected_dates[int(row.session_key)] for row in external_catalog.itertuples())):
        raise ValueError("External normalized session dates differ from the complete frozen catalog")
    bindings[original] = original_hash
    descriptions,seen_directories = {},set()
    for name,relative in models.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}",name):
            raise ValueError("Model identifiers must be short lowercase identifiers")
        canonical_directory = _path(root,relative)
        if canonical_directory in seen_directories:
            raise ValueError("Candidate aliases identify the same point artifact")
        seen_directories.add(canonical_directory)
        relative = _relative(root,canonical_directory)
        metadata,files,kind = heldout_protocol._point_inputs(root,relative)
        if (metadata.get("kind") not in {"native_catboost_pace","portable_point_ensemble"}
                or metadata.get("artifact_type") is not None):
            raise ValueError("External evaluation supports the declared native and portable ensemble point exports only")
        if metadata["dataset_sha256"] != original_hash:
            raise ValueError("Every external candidate must retain the original fitted corpus identity")
        bindings.update(files)
        descriptions[name] = {"directory":relative,"kind":kind,"selected_model":metadata["selected_model"],
            "model_sha256":metadata["model_sha256"],"fitted_corpus_sha256":metadata["dataset_sha256"]}
    if not descriptions or len({value["directory"] for value in descriptions.values()}) != len(descriptions):
        raise ValueError("Choose distinct concrete exported point candidates")
    return release,bindings,descriptions


def _marker(root: Path, model: dict, dataset_hash: str) -> Path:
    return _path(root,model["directory"]) / f"external_access_{dataset_hash[:16]}.json"


def freeze_external_protocol(root: str | Path, protocol_relative: str, original_relative: str,
        release_relative: str, models: dict[str,str], results_relative: str,
        bootstrap_repetitions: int = 2000, bootstrap_seed: int = 571) -> ProtocolHandle:
    root = Path(root).resolve()
    if type(bootstrap_repetitions) is not int or bootstrap_repetitions < 100 or type(bootstrap_seed) is not int or bootstrap_seed < 0:
        raise ValueError("Use an integer bootstrap count >=100 and nonnegative integer seed")
    if _path(root,protocol_relative).exists() or _path(root,results_relative).exists():
        raise FileExistsError("External protocol and results destinations must be new")
    release,bindings,descriptions = _bindings(root,original_relative,release_relative,models)
    for model in descriptions.values():
        if _marker(root,model,release["dataset_sha256"]).exists():
            raise ValueError("This frozen model already accessed this external corpus")
    document = {"version":VERSION,"original_corpus":original_relative,"external_release":release_relative,
        "models":models,"model_descriptions":descriptions,"input_bindings":bindings,
        "sources":_sources(root),"versions":heldout_protocol._versions(),"results_directory":results_relative,
        "bootstrap_repetitions":bootstrap_repetitions,"bootstrap_seed":bootstrap_seed,
        "policy":"All selected external sessions; no split remapping, fitting, model selection or retuning",
        "estimand":"Retrospectively clean dry green non-pit numbered lap at its start",
        "readiness":"Release QA alone is insufficient; this concrete immutable protocol gates evaluation"}
    digest = _write_exclusive(_path(root,protocol_relative),document)
    return ProtocolHandle(root,protocol_relative,digest)


def verify_external_protocol(handle: ProtocolHandle) -> dict:
    root = Path(handle.root).resolve()
    path = _path(root,handle.protocol_relative_path)
    if _sha(path) != handle.expected_sha256:
        raise ValueError("External protocol checksum changed")
    document = _json(path)
    if document.get("version") != VERSION or document["sources"] != _sources(root) or document["versions"] != heldout_protocol._versions():
        raise ValueError("External evaluator source/runtime changed")
    _,bindings,descriptions = _bindings(root,document["original_corpus"],document["external_release"],document["models"])
    if bindings != document["input_bindings"] or descriptions != document["model_descriptions"]:
        raise ValueError("External locked input or model declaration changed")
    _path(root,document["results_directory"])
    return document


def evaluate_external_points(handle: ProtocolHandle) -> dict:
    root = Path(handle.root).resolve()
    document = verify_external_protocol(handle)
    release,_ = _release(root,document["external_release"])
    output = _path(root,document["results_directory"])
    receipt = output/"receipt.json"
    markers = {_relative(root,_marker(root,model,release["dataset_sha256"])):{
        "protocol_sha256":handle.expected_sha256,"external_dataset_sha256":release["dataset_sha256"],"model":name}
        for name,model in document["model_descriptions"].items()}
    if receipt.exists():
        record = _json(receipt)
        expected = {**{_relative(root,output/name):None for name in ["evaluation.json","predictions.parquet"]},**markers}
        if record.get("protocol_sha256") != handle.expected_sha256 or set(record.get("files",{})) != set(expected):
            raise ValueError("External cached receipt binding is incomplete")
        for relative,digest in record["files"].items():
            path = _path(root,relative)
            if not path.is_file() or _sha(path) != digest:
                raise ValueError("External cached output/marker changed")
        for relative,expected_marker in markers.items():
            if _json(_path(root,relative)) != expected_marker:
                raise ValueError("External cached access marker changed")
        result = _json(output/"evaluation.json")
        if result.get("protocol_sha256") != handle.expected_sha256:
            raise ValueError("External cached result belongs to another protocol")
        return result
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Unsealed external outputs require explicit recovery before scoring again")
    for relative,expected_marker in markers.items():
        path = _path(root,relative)
        if path.exists():
            if _json(path) != expected_marker:
                raise ValueError("External access belongs to another concrete protocol")
        else:
            _write_exclusive(path,expected_marker)
    # No target-bearing external read happens above this boundary.
    raw = pd.read_parquet(_path(root,release["normalized_dataset_path"]))
    features = forecast.build_features(raw)
    eligible = features.loc[features.target_eligible].copy()
    if eligible.empty:
        raise ValueError("No eligible external targets")
    saved = eligible[["row_id","session_key","driver_number","lap_number","target_lap_time",
                       "prior_clean_median_5","prior_clean_last"]].copy()
    target = eligible.target_lap_time.to_numpy(float)
    references = {"last_clean":eligible.prior_clean_last.to_numpy(float),
        "median5":eligible.prior_clean_median_5.to_numpy(float),"median3":eligible.prior_clean_median_3.to_numpy(float),
        "aligned_drift":eligible.prior_clean_median_5.to_numpy(float)+forecast.CausalBaselineResidual("drift").predict(eligible[forecast.FEATURES])}
    result = {"protocol_sha256":handle.expected_sha256,"role":"frozen later-season external point evaluation",
        "external_dataset_sha256":release["dataset_sha256"],"fitted_corpus_sha256":_sha(_path(root,document["original_corpus"])),
        "estimand":document["estimand"],"coverage":{"recorded_laps":len(raw),"candidate_origins":len(features),
            "catalog_sessions":len(_json(_path(root,release["full_selected_catalog_path"]))),
            "recorded_races":int(raw.session_key.nunique()),
            "races_without_eligible_targets":sorted(int(key) for key in set(raw.session_key)-set(eligible.session_key)),
            "eligible_targets":len(eligible),"eligible_races":int(eligible.session_key.nunique()),
            "missing_start_or_insufficient_history":len(raw)-len(features),"target_quality_exclusions":len(features)-len(eligible)},
        "references":{name:forecast.metrics(target,prediction) for name,prediction in references.items()},"models":{},
        "limitations":["Conditional archival labels, not unrestricted live-race or causal pit-plan predictions",
            "Race bootstrap measures metric variability; it is not a prediction interval or an absolute guarantee"]}
    with threadpool_limits(limits=2):
        for name,model in document["model_descriptions"].items():
            predictor = predictors.load_predictor(_path(root,model["directory"]))
            if model["kind"]=="native_catboost_pace":
                point = predictor.predict_features(eligible)
                interval = {"scope":"Point-only; no interval fields"}
            else:
                point,lower,upper = forecast.predict_bundle(predictor.bundle,eligible)
                saved[name+"_lower90"],saved[name+"_upper90"] = lower,upper
                interval = {"scope":"Existing earlier one-step tree quantile providers and calibration correction",
                    "coverage":float(np.mean((target>=lower)&(target<=upper))),"mean_width_s":float(np.mean(upper-lower))}
            saved[name+"_prediction"] = point
            item = {**forecast.metrics(target,point),"model_sha256":model["model_sha256"],"interval":interval,
                "by_race":{str(key):forecast.metrics(group.target_lap_time.to_numpy(float),saved.loc[group.index,name+"_prediction"].to_numpy(float))
                           for key,group in eligible.groupby("session_key")}}
            if eligible.session_key.nunique()>=2:
                bootstrap = saved.assign(prediction=point,prior_clean_median_5=references["last_clean"])
                item["paired_vs_last_clean"] = analysis.paired_race_bootstrap(bootstrap,
                    repetitions=document["bootstrap_repetitions"],seed=document["bootstrap_seed"])
            result["models"][name] = item
    verify_external_protocol(handle)
    output.mkdir(parents=True,exist_ok=True)
    _write_exclusive(output/"evaluation.json",result)
    saved.to_parquet(output/"predictions.parquet",index=False)
    files = {_relative(root,output/name):_sha(output/name) for name in ["evaluation.json","predictions.parquet"]}
    files.update({relative:_sha(_path(root,relative)) for relative in markers})
    verify_external_protocol(handle)
    _write_exclusive(receipt,{"protocol_sha256":handle.expected_sha256,"files":files})
    return result
