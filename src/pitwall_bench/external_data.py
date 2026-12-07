"""Freeze and acquire reserved older-than-48h 2026 public archives, never train.

The existing quality-v2 parser is copied unchanged before any HTTP request.
Eligibility and all raw response bytes are preserved separately from 2023-25.
QA readiness does not authorize external model evaluation: a separate concrete
model/source/protocol lock is required by the external evaluator.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .campaign import is_same_process, process_identity


ROLE="external_temporal_test_reserved"
DEFAULT_OUTPUT="artifacts/datasets/season-2026-external"
REQUIRED={"session_key","year","country_name","circuit_short_name","session_date","driver_number",
    "lap_number","lap_duration","compound","tyre_age","stint_number","date_start","lap_end_time",
    "available_at","is_pit_in_lap","is_pit_out_lap","is_neutralized","is_clean_target",
    "track_temperature","air_temperature","rainfall","interval","gap_to_leader",
    "weather_observed_at","weather_available_at","interval_observed_at","interval_available_at"}


def sha(path):
    result=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def immutable(path,value):
    payload=json.dumps(value,indent=2,sort_keys=True,allow_nan=False).encode()
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=payload:raise ValueError(f"Frozen document differs: {path.name}")
    else:
        with path.open("xb") as stream:stream.write(payload)
    return sha(path)


def relative(root,path):
    path=Path(path).resolve();root=Path(root).resolve()
    if not path.is_relative_to(root):raise ValueError("External artifact path escapes workspace")
    return path.relative_to(root).as_posix()


def output_path(root,output):
    root=Path(root).resolve();path=(root/output).resolve()
    if not path.is_relative_to(root/"artifacts/datasets") or path==root/"artifacts/datasets":
        raise ValueError("Reserved output must be a separate artifacts/datasets child")
    if len(path.relative_to(root/"artifacts/datasets").parts)!=1:
        raise ValueError("Reserved output must be a separate top-level dataset child")
    if path.name in {"quality-v2","development"}:raise ValueError("Cannot replace an existing corpus")
    return path


def prepare(root,output=DEFAULT_OUTPUT,now=None):
    """Local only: freezes extraction source, eligibility time and role first."""
    root=Path(root).resolve();target=output_path(root,output)
    if target.exists():raise FileExistsError("Reserved acquisition requires a fresh output; existing corpora/snapshots are never overwritten")
    now=(now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    package=Path(__file__).resolve().parent
    sources={}
    for name in ["__init__.py","data.py","replay.py","campaign.py","external_data.py"]:
        source=package/name;destination=target/"source/pitwall_bench"/name
        destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,destination)
        if sha(source)!=sha(destination):raise ValueError("Source changed during reserved snapshot")
        sources[name]=sha(destination)
    manifest={"frozen_before_first_http":True,"sources":sources,"parser_source_sha256":sources["data.py"],
        "normalization":"existing quality-v2 parser unchanged","role":ROLE}
    manifest_sha=immutable(target/"parser_manifest.json",manifest)
    protected={}
    for name in ["data/laps.parquet","data/selected_sessions.json","artifacts/datasets/quality-v2/laps.parquet",
        "artifacts/datasets/quality-v2/selected_sessions.json","artifacts/datasets/quality-v2/quality_release.json",
        "artifacts/direct_horizon/quality-v2-seed42-h1-10/direct_bundle.joblib",
        "artifacts/ensemble/quality-v2-tree73-neural256-mae17/pace_bundle.joblib",
        "artifacts/boosting/quality-v2-family-v1/runs/depth6-mae-s17/point_model.cbm"]:
        if (root/name).exists():protected[name]=sha(root/name)
    plan={"schema_version":1,"dataset_role":ROLE,"created_at_utc":now.isoformat(),
        "frozen_metadata_reference_utc":now.isoformat(),"eligibility_cutoff_utc":(now-timedelta(hours=48)).isoformat(),
        "minimum_age_hours":48,"eligibility_rule":"year=2026; session_name=Race; not cancelled; valid date_start/date_end; date_end strictly before frozen cutoff",
        "query":{"endpoint":"sessions","params":{"year":2026,"session_name":"Race"}},
        "endpoints":list(data.ENDPOINTS),"min_interval_seconds":2.,"retries":5,"timeout_seconds":45.,
        "latency_seconds":0.,"authentication":"none; public historical OpenF1 only; stop on401/403",
        "parser_manifest_path":relative(root,target/"parser_manifest.json"),"parser_manifest_sha256":manifest_sha,
        "protected_original_inputs":protected,
        "versions":{key:importlib.metadata.version(key) for key in ["numpy","pandas","pyarrow"]},
        "python":sys.version.split()[0],"ready_for_training":False,"predictions_fitting_or_tuning_permitted":False,
        "qa_policy":{"hard_fail":"catalog/source/provenance drift, failed selected acquisition/normalization, missing selected lap coverage, schema/key/asof violations",
            "warnings":"optional empty feeds, missing values, invalid-duration/source-gap/control-quality flags retained; no outcome-based session removal"}}
    immutable(target/"acquisition_plan.json",plan)
    release={"schema_version":1,"dataset_role":ROLE,"normalized_dataset_path":relative(root,target/"laps.parquet"),
        "dataset_sha256":None,"frozen_metadata_reference_utc":plan["frozen_metadata_reference_utc"],
        "eligibility_cutoff_utc":plan["eligibility_cutoff_utc"],"minimum_age_hours":48,
        "full_selected_catalog_path":relative(root,target/"selected_sessions.json"),"full_selected_catalog_sha256":None,
        "metadata_catalog_sha256":None,"parser_manifest_path":plan["parser_manifest_path"],"parser_manifest_sha256":manifest_sha,
        "raw_source_manifest_path":relative(root,target/"source_manifest.json"),"raw_source_manifest_sha256":None,
        "qa_report_path":relative(root,target/"qa_summary.json"),"qa_report_sha256":None,
        "qa_passed":False,"ready_for_training":False,"ready_for_external_evaluation":False,
        "external_evaluation_requires_frozen_protocol":True,"evaluation_authorized":False,
        "state":"prepared; no HTTP requested; no model predictions or fitting"}
    data._json_write(target/"external_release.json",release)
    return plan


def eligible_catalog(listing,cutoff):
    cutoff=pd.Timestamp(cutoff);selected=[];excluded=[]
    for session in listing:
        reasons=[]
        if session.get("year")!=2026:reasons.append("wrong_year")
        if session.get("session_name")!="Race":reasons.append("not_race")
        if session.get("is_cancelled") in (True,"true","True",1):reasons.append("cancelled")
        start=pd.to_datetime(session.get("date_start"),utc=True,errors="coerce")
        end=pd.to_datetime(session.get("date_end"),utc=True,errors="coerce")
        if pd.isna(start) or pd.isna(end):reasons.append("missing_or_invalid_dates")
        elif end<start:reasons.append("end_before_start")
        elif not end<cutoff:reasons.append("not_strictly_older_than_48h_at_freeze")
        if not session.get("session_key"):reasons.append("missing_session_key")
        if reasons:excluded.append({"session":session,"reasons":reasons})
        else:selected.append(session)
    selected.sort(key=lambda item:(item["date_start"],item["session_key"]))
    keys=[item["session_key"] for item in selected]
    if len(set(keys))!=len(keys):raise ValueError("Duplicate eligible metadata session key")
    return selected,excluded


def verify_snapshot(root,target,require_frozen_context=True):
    plan=read(target/"acquisition_plan.json");manifest=read(target/"parser_manifest.json")
    if sha(target/"parser_manifest.json")!=plan["parser_manifest_sha256"]:raise ValueError("Parser manifest changed")
    for name,digest in manifest["sources"].items():
        if Path(name).name!=name or sha(target/"source/pitwall_bench"/name)!=digest:raise ValueError("Frozen source changed")
    if require_frozen_context and Path(__file__).resolve()!=target/"source/pitwall_bench/external_data.py":
        raise ValueError("Run acquisition from its frozen source package")
    if plan["dataset_role"]!=ROLE or plan["ready_for_training"] is not False:raise ValueError("Reserved role changed")
    for name,digest in plan["protected_original_inputs"].items():
        if sha(root/name)!=digest:raise ValueError(f"Protected original input changed: {name}")
    return plan


def quality_checks(frame,selected,failures,cutoff=None):
    violations=[];keys={int(item["session_key"]) for item in selected}
    if failures:violations.append("selected_acquisition_or_normalization_failures")
    if frame.empty:violations.append("empty_normalized_dataset")
    if REQUIRED-set(frame):violations.append("required_schema_fields_missing")
    if not frame.empty and not REQUIRED-set(frame):
        if set(frame.session_key.astype(int))!=keys:violations.append("selected_catalog_coverage_mismatch")
        if frame.duplicated(["session_key","driver_number","lap_number"]).any():violations.append("duplicate_normalized_keys")
        if not frame.year.eq(2026).all():violations.append("non2026_normalized_rows")
        if not (frame.driver_number.gt(0)&frame.lap_number.gt(0)).all():violations.append("invalid_normalized_identifiers")
        if cutoff is not None and frame.date_start.ge(pd.Timestamp(cutoff)).any():violations.append("recent_lap_starts_outside_frozen_age_scope")
        for field in ["weather_observed_at","weather_available_at","interval_observed_at","interval_available_at"]:
            if (frame[field]>frame.date_start).any():violations.append("future_asof_"+field)
        if (frame.available_at<frame.lap_end_time).any():violations.append("label_published_before_completion")
        if frame.tyre_age.dropna().lt(0).any():violations.append("negative_tyre_age")
        clean=frame.is_clean_target
        if (clean&(frame.is_neutralized|frame.is_pit_in_lap|frame.is_pit_out_lap)).any():violations.append("clean_target_quality_contradiction")
    return {"qa_passed":not violations,"hard_violations":violations,"selected_races":len(selected),
        "normalized_races":int(frame.session_key.nunique()) if not frame.empty else 0,"normalized_rows":len(frame),
        "null_counts":{name:int(value) for name,value in frame.isna().sum().items()},
        "scope":"schema/source/control/timestamp integrity only; no predictions, fitting, ranking or performance evaluation"}


def acquire(root,output=DEFAULT_OUTPUT):
    root=Path(root).resolve();target=output_path(root,output);plan=verify_snapshot(root,target)
    if (target/"download_complete.json").exists():raise FileExistsError("Terminal acquisition exists; inspect rather than repeat")
    lock=target/"acquisition.lock"
    if lock.exists():
        old=read(lock)
        if is_same_process(old.get("pid"),old.get("process_creation_identity")):raise RuntimeError("Reserved acquisition producer already live")
        lock.unlink()
    identity={"pid":os.getpid(),"process_creation_identity":process_identity(os.getpid())}
    with lock.open("x") as stream:json.dump(identity,stream)
    state={**identity,"phase":"running","started_at_utc":datetime.now(timezone.utc).isoformat(),
        "dataset_role":ROLE,"completed_sessions":0,"failures":[],"ready_for_training":False}
    def status(**values):
        state.update(values,heartbeat_at_utc=datetime.now(timezone.utc).isoformat())
        data._json_write(target/"acquisition_status.json",state)
    status()
    try:
        client=data.OpenF1Client(target,min_interval=plan["min_interval_seconds"],retries=plan["retries"],timeout=plan["timeout_seconds"])
        listing=client.fetch("sessions",plan["query"]["params"],"sessions_2026.json")
        selected,excluded=eligible_catalog(listing,plan["eligibility_cutoff_utc"])
        catalog_sha=immutable(target/"selected_sessions.json",selected)
        immutable(target/"metadata_catalog.json",listing)
        metadata_sha=sha(target/"raw/sessions_2026.json")
        immutable(target/"eligibility_manifest.json",{"dataset_role":ROLE,"cutoff_utc":plan["eligibility_cutoff_utc"],
            "metadata_reference_utc":plan["frozen_metadata_reference_utc"],"metadata_sha256":metadata_sha,
            "full_selected_catalog_sha256":catalog_sha,"selected_count":len(selected),"excluded_count":len(excluded),"excluded":excluded})
        release=read(target/"external_release.json")
        release.update(full_selected_catalog_sha256=catalog_sha,metadata_catalog_sha256=metadata_sha,state="acquiring reserved archives; not available for training or evaluation")
        data._json_write(target/"external_release.json",release)
        frames=[];failures=[];attempted=[];endpoint_records=[];authorization_blocked=False
        for position,session in enumerate(selected,1):
            key=int(session["session_key"]);attempted.append(key);raw={};issues=[]
            status(active_session_key=key,selected_sessions=len(selected),position=position)
            print(json.dumps({"event":"reserved_session_started","position":position,"total":len(selected),"session_key":key}),flush=True)
            for endpoint in plan["endpoints"]:
                status(active_endpoint=endpoint)
                try:
                    values=client.fetch(endpoint,{"session_key":key},f"2026/{key}/{endpoint}.json")
                    raw[endpoint]=values
                    mismatched=sum(str(item.get("session_key"))!=str(key) for item in values if item.get("session_key") is not None)
                    if mismatched:raise ValueError(f"{mismatched} raw records have a different session identity")
                    duplicate=0
                    if endpoint=="laps" and values:
                        table=pd.DataFrame(values)
                        if {"driver_number","lap_number"}<=set(table):duplicate=int(table.duplicated(["driver_number","lap_number"]).sum())
                    endpoint_records.append({"session_key":key,"endpoint":endpoint,"rows":len(values),"empty":not values,"raw_duplicate_laps":duplicate,"status":"cached_or_downloaded"})
                    print(json.dumps({"endpoint":endpoint,"rows":len(values)}),flush=True)
                except Exception as error:
                    code=getattr(error,"code",getattr(getattr(error,"__cause__",None),"code",None))
                    issue={"endpoint":endpoint,"error_type":type(error).__name__,"message":str(error),"http_status":code}
                    issues.append(issue);endpoint_records.append({"session_key":key,**issue,"status":"failed"})
                    if code in (401,403):authorization_blocked=True;break
                    if code==429:client.min_interval=min(10.,client.min_interval*2)
            try:
                if issues:raise ValueError("At least one required endpoint request failed")
                frame=data.normalize_session(session,raw,plan["latency_seconds"])
                if frame.empty:raise ValueError("No normalized lap rows returned")
                frames.append(frame)
            except Exception as error:
                failures.append({"session_key":key,"endpoint_failures":issues,"normalization_error":str(error)})
            current=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
            data.write_dataset(current,target,client.records,failures)
            status(completed_sessions=len(frames),failures=failures,normalized_rows=len(current))
            if authorization_blocked:break
        frame=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
        data.write_dataset(frame,target,client.records,failures)
        data._json_write(target/"source_manifest.json",{"sources":client.records,"assumptions":data.ASSUMPTIONS,"dataset_role":ROLE})
        immutable(target/"endpoint_inventory.json",{"records":endpoint_records,"failures":failures,
            "selected_session_keys":[int(item["session_key"]) for item in selected],"attempted_session_keys":attempted,
            "not_attempted_session_keys":[int(item["session_key"]) for item in selected if int(item["session_key"]) not in attempted]})
        source_checks=[]
        for record in client.records:
            valid=sha(target/record["path"])==record["sha256"]
            source_checks.append({"path":record["path"],"sha256":record["sha256"],"verified":valid})
        qa=quality_checks(frame,selected,failures,plan["eligibility_cutoff_utc"])
        if not all(item["verified"] for item in source_checks):qa["hard_violations"].append("raw_source_checksum_mismatch")
        if len(attempted)!=len(selected):qa["hard_violations"].append("selected_sessions_not_attempted")
        original_catalog=root/"data/selected_sessions.json"
        if original_catalog.exists() and selected:
            previous=max(pd.Timestamp(item["date_start"]) for item in read(original_catalog))
            after=all(pd.Timestamp(item["date_start"])>previous for item in selected)
            qa["external_dates_strictly_after_original_catalog"]=after
            if not after:qa["hard_violations"].append("external_dates_overlap_original_catalog")
        qa["qa_passed"]=not qa["hard_violations"]
        qa.update(raw_assets_checked=len(source_checks),empty_assets=[item for item in endpoint_records if item.get("empty")],
            raw_duplicate_laps=sum(item.get("raw_duplicate_laps",0) for item in endpoint_records),raw_checks=source_checks)
        verify_snapshot(root,target)
        immutable(target/"qa_summary.json",qa)
        completion={"terminal":True,"completed_at_utc":datetime.now(timezone.utc).isoformat(),"dataset_role":ROLE,
            "selected":len(selected),"attempted":len(attempted),"successful":len(frames),"failed":len(failures),
            "authorization_blocked":authorization_blocked,"rows":len(frame),"failures":failures,
            "dataset_sha256":sha(target/"laps.parquet") if (target/"laps.parquet").exists() else None,
            "full_selected_catalog_sha256":catalog_sha,"ready_for_training":False,"qa_passed":qa["qa_passed"]}
        immutable(target/"download_complete.json",completion)
        release.update(dataset_sha256=completion["dataset_sha256"],raw_source_manifest_sha256=sha(target/"source_manifest.json") if (target/"source_manifest.json").exists() else None,
            qa_report_sha256=sha(target/"qa_summary.json"),qa_passed=qa["qa_passed"],ready_for_training=False,
            ready_for_external_evaluation=qa["qa_passed"],external_evaluation_requires_frozen_protocol=True,evaluation_authorized=False,
            state="QA-ready reserved external data; evaluation still requires separate frozen protocol" if qa["qa_passed"] else "reserved acquisition terminal; QA not passed; evaluation not allowed")
        data._json_write(target/"external_release.json",release)
        status(phase="completed" if qa["qa_passed"] else "completed_qa_failed",active_session_key=None,active_endpoint=None,qa_passed=qa["qa_passed"])
        print(json.dumps(completion),flush=True)
        return release
    finally:
        if lock.exists() and read(lock)==identity:lock.unlink()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","acquire"])
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--output",default=DEFAULT_OUTPUT)
    args=parser.parse_args()
    result=prepare(args.root,args.output) if args.action=="prepare" else acquire(args.root,args.output)
    print(json.dumps({key:result.get(key) for key in ["dataset_role","eligibility_cutoff_utc","qa_passed","ready_for_training","ready_for_external_evaluation"]}),flush=True)


if __name__=="__main__":main()
