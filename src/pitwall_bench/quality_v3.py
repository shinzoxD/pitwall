"""Frozen, offline V3 renormalization of the unchanged70/20 race catalogs.

No network, forecast features, prediction, fitting or scoring paths are used.
Raw response bytes remain in their original immutable caches.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import pandas as pd
from . import data

LABELS=['is_neutralized','is_control_release_uncertain_lap','is_restart_lap','is_clean_target']
KEYS=['session_key','driver_number','lap_number']
FAMILIES={
    'quality-v3':{'parent':'artifacts/datasets/quality-v2','raw':'data','role':'quality_corrected_original_70',
        'expected_races':70,'years':[2023,2024,2025]},
    'season-2026-external-v3':{'parent':'artifacts/datasets/season-2026-external',
        'raw':'artifacts/datasets/season-2026-external','role':'external_temporal_test_reserved',
        'expected_races':20,'years':[2026]}}

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def immutable(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2,allow_nan=False)
def relative(root,path):
    path=Path(path).resolve();root=Path(root).resolve()
    if not path.is_relative_to(root):raise ValueError('Path escapes trusted root')
    return path.relative_to(root).as_posix()

def prepare(root,name):
    root=Path(root).resolve();family=FAMILIES[name];target=root/'artifacts/datasets'/name
    if target.exists():raise FileExistsError('V3 output must be new; no existing release is overwritten')
    parent=root/family['parent'];raw=root/family['raw']
    previous_marker=read(parent/('external_release.json' if family['role']=='external_temporal_test_reserved' else 'quality_release.json'))
    if sha(parent/'laps.parquet')!=previous_marker['dataset_sha256']:raise ValueError('Parent dataset hash differs')
    target.mkdir(parents=True)
    sources={}
    for filename in ['__init__.py','data.py','replay.py','quality_v3.py']:
        source=Path(__file__).parent/filename;destination=target/'source/pitwall_bench'/filename
        destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,destination)
        sources[filename]=sha(destination)
        if sources[filename]!=sha(source):raise ValueError('Source changed while freezing')
    parser={'frozen_before_normalization':True,'sources':sources,'parser_source_sha256':sources['data.py'],
        'parser_version':'control_v3_pending_standing_rolling_restart_intent','normalization':'offline correction; same unchanged raw assets and catalog',
        'parent_parser_source_sha256':previous_marker.get('control_source_sha256',read(parent/'parser_manifest.json')['parser_source_sha256'] if (parent/'parser_manifest.json').exists() else None)}
    immutable(target/'parser_manifest.json',parser)
    protected={}
    for base in [root/'data',root/'artifacts/datasets/quality-v2',root/'artifacts/datasets/season-2026-external']:
        for filename in ['laps.parquet','selected_sessions.json','source_manifest.json','download_complete.json','quality_release.json',
                         'external_release.json','parser_manifest.json','acquisition_plan.json','qa_summary.json']:
            path=base/filename
            if path.exists():protected[relative(root,path)]=sha(path)
    plan={**family,'name':name,'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'network_permitted':False,
        'parser_manifest_sha256':sha(target/'parser_manifest.json'),'parent_dataset_sha256':sha(parent/'laps.parquet'),
        'catalog_sha256':sha(parent/'selected_sessions.json'),'parent_raw_manifest_sha256':sha(raw/'source_manifest.json'),
        'protected_original_inputs':protected,'ready_for_training':False,
        'versions':{name:importlib.metadata.version(name) for name in ['numpy','pandas','pyarrow']},'python':sys.version.split()[0],
        'label_policy':'Only objective parser quality labels may change; no forecast fitting/feature construction/scoring',
        'raw_assets_duplicated':0}
    immutable(target/'normalization_plan.json',plan)
    data._json_write(target/'build_status.json',{'phase':'prepared','ready_for_training':False,'ready_for_external_evaluation':False})
    return plan

def verify(root,target):
    plan=read(target/'normalization_plan.json');manifest=read(target/'parser_manifest.json')
    if Path(__file__).resolve()!=target/'source/pitwall_bench/quality_v3.py':raise ValueError('Run only from frozen V3 source')
    if sha(target/'parser_manifest.json')!=plan['parser_manifest_sha256']:raise ValueError('Parser manifest changed')
    for name,digest in manifest['sources'].items():
        if Path(name).name!=name or sha(target/'source/pitwall_bench'/name)!=digest:raise ValueError('Frozen parser/source changed')
    for name,digest in plan['protected_original_inputs'].items():
        if sha(root/name)!=digest:raise ValueError('Protected original input changed: '+name)
    return plan

def label_diff(parent,current):
    left=parent.sort_values(KEYS).reset_index(drop=True);right=current.sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(left[KEYS],right[KEYS],check_exact=True)
    pd.testing.assert_frame_equal(left.drop(columns=LABELS),right.drop(columns=LABELS),check_exact=True)
    result=left[KEYS].copy()
    for name in LABELS:
        result[name+'_parent']=left[name];result[name+'_v3']=right[name]
        result[name+'_changed']=left[name].ne(right[name])
    result['any_label_changed']=result[[name+'_changed' for name in LABELS]].any(axis=1)
    return result

def qa(frame,selected,years):
    violations=[]
    if frame.empty:violations.append('empty_dataset')
    if len(selected)!=len({int(row['session_key']) for row in selected}):violations.append('duplicate_catalog_key')
    if set(frame.session_key)!={int(row['session_key']) for row in selected}:violations.append('catalog_coverage')
    if set(frame.year)!=set(years):violations.append('unexpected_years')
    if frame.duplicated(KEYS).any():violations.append('duplicate_lap_key')
    if not (frame.driver_number.gt(0)&frame.lap_number.gt(0)).all():violations.append('nonpositive_id')
    for name in ['weather_observed_at','weather_available_at','interval_observed_at','interval_available_at']:
        if (frame[name]>frame.date_start).any():violations.append('future_asof_'+name)
    if (frame.available_at<frame.lap_end_time).any():violations.append('label_before_completion')
    if frame.tyre_age.dropna().lt(0).any():violations.append('negative_tyre_age')
    if (frame.is_clean_target & (frame.is_neutralized|frame.is_control_release_uncertain_lap|frame.is_pit_in_lap|frame.is_pit_out_lap|frame.is_restart_lap)).any():violations.append('contradictory_clean_flag')
    dates={int(row['session_key']):pd.Timestamp(row['date_start']) for row in selected}
    if any(pd.Timestamp(row.session_date)!=dates[int(row.session_key)] for row in frame[['session_key','session_date']].drop_duplicates().itertuples()):violations.append('session_date_metadata_mismatch')
    return {'qa_passed':not violations,'hard_violations':violations,'normalized_rows':len(frame),
        'normalized_races':int(frame.session_key.nunique()),'selected_races':len(selected),
        'null_counts':{key:int(value) for key,value in frame.isna().sum().items()},
        'scope':'Data provenance, schema, chronological inputs and objective control-quality labels only; no model outcomes'}

def rebuild(root,name):
    root=Path(root).resolve();target=root/'artifacts/datasets'/name;plan=verify(root,target)
    if (target/'download_complete.json').exists():raise FileExistsError('Terminal V3 rebuild already exists')
    parent=root/plan['parent'];raw_root=root/plan['raw']
    selected=read(parent/'selected_sessions.json')
    if len(selected)!=plan['expected_races']:raise ValueError('Selected catalog count changed')
    if sha(raw_root/'source_manifest.json')!=plan['parent_raw_manifest_sha256']:raise ValueError('Raw manifest changed')
    expected={row['url']:row['sha256'] for row in read(raw_root/'source_manifest.json')['sources']}
    records=[];frames=[];control_audits=[]
    def cached(path):
        metadata=read(path.with_suffix('.meta.json'));digest=sha(path)
        if digest!=metadata['sha256'] or digest!=expected[metadata['url']]:raise ValueError('Raw cache checksum drift: '+relative(root,path))
        records.append({**metadata,'path':relative(root,path),'raw_cache_root':relative(root,raw_root)})
        return read(path)
    for year in plan['years']:cached(raw_root/'raw'/f'sessions_{year}.json')
    for position,session in enumerate(selected,1):
        key=int(session['session_key']);raw={name:cached(raw_root/'raw'/str(session['year'])/str(key)/(name+'.json')) for name in data.ENDPOINTS}
        frames.append(data.normalize_session(session,raw))
        history=data.control_history(raw['race_control'])
        control_audits.append({'session_key':key,'standing_announcements':[row for row in raw['race_control'] if 'STANDING START' in row.get('message','')],
            'starts':[value.isoformat() for value in history['starts']],
            'uncertain_releases':[{**row,'date':row['date'].isoformat()} for row in history['uncertain_releases']],
            'parser_version':history['parser_version']})
        data._json_write(target/'build_status.json',{'phase':'normalizing','completed_sessions':position,'selected_sessions':len(selected),
            'active_session_key':key,'ready_for_training':False,'ready_for_external_evaluation':False})
        print(json.dumps({'phase':'offline_v3_normalize','corpus':name,'session_key':key,'completed':position,'total':len(selected)}),flush=True)
    frame=pd.concat(frames,ignore_index=True);previous=pd.read_parquet(parent/'laps.parquet')
    changes=label_diff(previous,frame)
    per_race=[]
    for key,group in changes.groupby('session_key',sort=True):
        row={'session_key':int(key),'rows':len(group),'changed_rows':int(group.any_label_changed.sum())}
        for column in LABELS:
            row[column+'_added']=int((~group[column+'_parent']&group[column+'_v3']).sum())
            row[column+'_removed']=int((group[column+'_parent']&~group[column+'_v3']).sum())
        per_race.append(row)
    checks=qa(frame,selected,plan['years'])
    checks.update(raw_assets_checked=len(records),raw_assets_duplicated=0,nonlabel_columns_exactly_unchanged=True,
        catalog_sha256=plan['catalog_sha256'],parser_source_sha256=read(target/'parser_manifest.json')['parser_source_sha256'])
    if not checks['qa_passed']:raise ValueError('V3 QA failed: '+str(checks['hard_violations']))
    frame.to_parquet(target/'laps.parquet',index=False)
    changes[changes.any_label_changed].to_parquet(target/'label_changes.parquet',index=False)
    (target/'selected_sessions.json').write_bytes((parent/'selected_sessions.json').read_bytes())
    immutable(target/'source_manifest.json',{'sources':records,'assumptions':data.ASSUMPTIONS,'raw_assets_duplicated':0,'dataset_role':plan['role']})
    immutable(target/'control_audit.json',{'sessions':control_audits,'scope':'Parser semantics; no forecasts or outcomes'})
    immutable(target/'qa_summary.json',checks)
    immutable(target/'quality_report.json',data.quality_report(frame,records,[]))
    digest=sha(target/'laps.parquet')
    difference={'parent_dataset_sha256':plan['parent_dataset_sha256'],'dataset_sha256':digest,'rows':len(frame),'races':len(selected),
        'changed_rows':int(changes.any_label_changed.sum()),'per_race':per_race,'affected_races':[row for row in per_race if row['changed_rows']],
        'nonlabel_columns_exactly_unchanged':True,'clean_parent':int(previous.is_clean_target.sum()),'clean_v3':int(frame.is_clean_target.sum()),
        'catalog_sha256':plan['catalog_sha256'],'raw_assets_duplicated':0,'dataset_role':plan['role']}
    immutable(target/'quality_diff.json',difference)
    verify(root,target)
    immutable(target/'download_complete.json',{'terminal':True,'completed_at_utc':datetime.now(timezone.utc).isoformat(),
        'attempted':len(selected),'successful':len(selected),'failures':[],'all_selected_sessions_succeeded':True,
        'dataset_sha256':digest,'rows':len(frame),'qa_passed':True,'network_requests':0,'raw_assets_duplicated':0})
    if plan['role']=='external_temporal_test_reserved':
        old=read(parent/'external_release.json')
        for filename in ['metadata_catalog.json','eligibility_manifest.json']:(target/filename).write_bytes((parent/filename).read_bytes())
        release={**old,'normalized_dataset_path':relative(root,target/'laps.parquet'),'dataset_sha256':digest,
            'full_selected_catalog_path':relative(root,target/'selected_sessions.json'),'full_selected_catalog_sha256':sha(target/'selected_sessions.json'),
            'parser_manifest_path':relative(root,target/'parser_manifest.json'),'parser_manifest_sha256':sha(target/'parser_manifest.json'),
            'raw_source_manifest_path':relative(root,target/'source_manifest.json'),'raw_source_manifest_sha256':sha(target/'source_manifest.json'),
            'qa_report_path':relative(root,target/'qa_summary.json'),'qa_report_sha256':sha(target/'qa_summary.json'),
            'ready_for_training':False,'ready_for_external_evaluation':True,'evaluation_authorized':False,
            'supersedes_normalization_release':relative(root,parent/'external_release.json'),'parent_release_sha256':sha(parent/'external_release.json'),
            'state':'Offline V3 QA-ready reserved external data; separate concrete model/protocol freeze still required'}
        release.update(ready_for_external_evaluation=False,state='V3 draft; semantic per-affected-session QA pending')
    else:
        release={'dataset_role':plan['role'],'ready_for_training':True,'dataset_sha256':digest,'parent_dataset_sha256':plan['parent_dataset_sha256'],
            'control_source_sha256':read(target/'parser_manifest.json')['parser_source_sha256'],'catalog_sha256':sha(target/'selected_sessions.json'),
            'rows':len(frame),'races':len(selected),'qa_passed':True,'qa_report_path':relative(root,target/'qa_summary.json'),
            'parser_manifest_sha256':sha(target/'parser_manifest.json'),'quality_diff':relative(root,target/'quality_diff.json'),
            'scope':'Objective archive-quality correction; no model trained or scored; original catalog/splits unchanged'}
        release.update(ready_for_training=False,state='V3 draft; semantic per-affected-session QA pending')
    immutable(target/'release_draft.json',release)
    data._json_write(target/'build_status.json',{'phase':'normalized_qa_passed_semantic_review_pending','ready_for_training':False,
        'ready_for_external_evaluation':False,'dataset_sha256':digest})
    print(json.dumps({'phase':'normalized_qa_passed_semantic_review_pending','corpus':name,'dataset_sha256':digest,'rows':len(frame),'changed_rows':difference['changed_rows']}),flush=True)
    return release

def release_after_semantic_qa(root,name):
    root=Path(root).resolve();target=root/'artifacts/datasets'/name;plan=verify(root,target)
    release=read(target/'release_draft.json');audit=read(target/'semantic_qa.json')
    if (audit.get('passed') is not True or audit.get('all_affected_sessions_audited') is not True
            or audit.get('dataset_sha256')!=sha(target/'laps.parquet')
            or audit.get('parser_source_sha256')!=read(target/'parser_manifest.json')['parser_source_sha256']
            or audit.get('catalog_sha256')!=sha(target/'selected_sessions.json')):
        raise ValueError('Complete dataset/parser/catalog-bound semantic QA is required')
    release.update(semantic_qa_path=relative(root,target/'semantic_qa.json'),semantic_qa_sha256=sha(target/'semantic_qa.json'))
    if plan['role']=='external_temporal_test_reserved':
        release.update(ready_for_training=False,ready_for_external_evaluation=True,evaluation_authorized=False,
            state='V3 QA-ready reserved external data; separate concrete model/protocol freeze still required')
        filename='external_release.json'
    else:
        release.update(ready_for_training=True,state='V3 semantic/data QA passed; original catalog unchanged; no model scoring')
        filename='quality_release.json'
    immutable(target/filename,release)
    data._json_write(target/'build_status.json',{'phase':'released','ready_for_training':release['ready_for_training'],
        'ready_for_external_evaluation':release.get('ready_for_external_evaluation',False),'dataset_sha256':release['dataset_sha256']})
    return release

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','rebuild','release'])
    parser.add_argument('--root',type=Path,default=Path.cwd());parser.add_argument('--name',choices=list(FAMILIES),required=True)
    args=parser.parse_args();{'prepare':prepare,'rebuild':rebuild,'release':release_after_semantic_qa}[args.action](args.root,args.name)
if __name__=='__main__':main()
