#!/usr/bin/env python3
"""Prepare and execute a single fixed SegRefiner split on immutable HRNet OOF."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import fcntl
import gc
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from parcel_hrnet.engine import digest,save_json
from parcel_hrnet.data import temporal_settings
from parcel_segrefiner.training import validate_config,train,test


def now():return datetime.now(timezone.utc).isoformat()


@contextmanager
def lock_run(run):
    with (run/'execution.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def audit_coarse(c):
    coarse=Path(c['coarse_run'])
    proof=json.loads((coarse/'coarse/provenance_audit.json').read_text())
    if not proof['valid'] or json.loads((coarse/'queue_status.json').read_text())['status']!='completed':
        raise ValueError('A completed and audited global OOF dataset is required')
    manifest=coarse/'inputs/manifest.json'
    if digest(manifest)!=json.loads((coarse/'input_provenance.json').read_text())['manifest_sha256']:
        raise ValueError('HRNet input manifest changed')
    rows=json.loads(manifest.read_text())['rows']
    mode=temporal_settings(c)
    if json.loads(manifest.read_text()).get('temporal_mode','first')!=mode:
        raise ValueError('SegRefiner temporal mode differs from HRNet')
    if len(rows)!=proof['patches']:raise ValueError('OOF audit count mismatch')
    source_hash=digest(coarse/'source_provenance.json')
    files={'inputs/manifest.json':digest(manifest),'source_provenance.json':source_hash,
           'coarse/provenance_audit.json':digest(coarse/'coarse/provenance_audit.json')}
    for i,row in enumerate(rows):
        pid=row['patch_id'];base=coarse/'coarse/official_out_of_fold'
        meta_path=base/'metadata'/f'{pid}.json'
        meta=json.loads(meta_path.read_text())
        geo=row['fold']
        if meta['patch_id']!=pid or meta['geographic_fold']!=geo or geo not in meta['folds']['test'] or any(geo in meta['folds'][s] for s in ('train','val')):
            raise ValueError(f'Invalid OOF origin {pid}')
        if meta.get('temporal_mode','first')!=mode or meta['timestamp_index']!=(None if mode=='median' else 0) or meta['source_provenance_sha256']!=source_hash:
            raise ValueError(f'Wrong timestamp/source {pid}')
        if mode=='median' and (meta.get('source_dates')!=row['dates'] or meta.get('timestamp_count')!=len(row['dates'])):
            raise ValueError(f'Median acquisition provenance mismatch {pid}')
        for kind,key in [('images','image_sha256'),('targets','target_sha256')]:
            relative=f'inputs/{kind}/{pid}.npy'
            if digest(coarse/relative)!=row[key]:raise ValueError(f'Input changed {relative}')
            files[relative]=row[key]
        for kind,expected in meta['artifacts_sha256'].items():
            relative=f'coarse/official_out_of_fold/{kind}/{pid}.npy'
            if digest(coarse/relative)!=expected:raise ValueError(f'Coarse changed {relative}')
            files[relative]=expected
        files[str(meta_path.relative_to(coarse))]=digest(meta_path)
        mask=np.load(base/'masks'/f'{pid}.npy',allow_pickle=False)
        if mask.shape!=(128,128) or not np.isin(mask,[0,1]).all():raise ValueError(f'Invalid coarse {pid}')
        row['coarse_area']=int(mask.sum())
        if (i+1)%500==0:print(f'OOF input audit {i+1}/{len(rows)}',flush=True)
    return rows,files


def prepare(run,c):
    validate_config(c)
    if run.exists():
        if not (run/'config.json').exists() or json.loads((run/'config.json').read_text())!=c:
            raise ValueError('Existing run has a different or incomplete configuration')
        verify(run,c)
        return
    rows,files=audit_coarse(c)
    initial=Path(c['initial_checkpoint'])
    if not initial.is_file():raise ValueError(f'Missing pretrained LR weights: {initial}')
    manifest=dict(folds=c['splits'],rows={},full_counts={},used_counts={},counts={})
    for split,folds in c['splits'].items():
        selected=[r for r in rows if r['fold'] in folds]
        manifest['full_counts'][split]=len(selected)
        if c['max_samples']:
            # Smoke coverage selected from coarse only: empty, tiny, then any.
            prioritized=[r for r in selected if r['coarse_area']==0]+[r for r in selected if 0<r['coarse_area']<512]+selected
            chosen={}
            for r in prioritized:
                chosen.setdefault(r['patch_id'],r)
                if len(chosen)>=c['max_samples']:break
            selected=sorted(chosen.values(),key=lambda r:r['patch_id'])
        manifest['rows'][split]=selected;manifest['used_counts'][split]=len(selected)
        manifest['counts'][split]=dict(empty=sum(r['coarse_area']==0 for r in selected),nonempty_below_512=sum(0<r['coarse_area']<512 for r in selected))
    ids={s:{r['patch_id'] for r in selected} for s,selected in manifest['rows'].items()}
    if any(ids[a]&ids[b] for a,b in [('train','val'),('train','test'),('val','test')]):raise ValueError('Split overlap')
    run.mkdir(parents=True)
    code=run/'code'
    for name in ('parcel_segrefiner','parcel_hrnet','scripts','tests','configs'):
        shutil.copytree(ROOT/name,code/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    save_json(run/'config.json',c);save_json(run/'split_manifest.json',manifest)
    source_files={str(f.relative_to(code)):digest(f) for f in sorted(code.rglob('*')) if f.is_file()}
    save_json(run/'source_provenance.json',dict(created_at=now(),files=source_files,config_sha256=digest(run/'config.json'),split_manifest_sha256=digest(run/'split_manifest.json')))
    save_json(run/'input_provenance.json',dict(coarse_run=c['coarse_run'],files=files,initial_checkpoint_sha256=digest(initial)))
    save_json(run/'status.json',dict(status='prepared',prepared_at=now(),production_training_started=False,
                                   smoke_test=c['max_samples'] is not None,used_counts=manifest['used_counts']))
    print(f'Prepared {run}; splits={manifest["used_counts"]}; no training started',flush=True)


def verify(run,c):
    provenance=json.loads((run/'source_provenance.json').read_text())
    if digest(run/'config.json')!=provenance['config_sha256'] or digest(run/'split_manifest.json')!=provenance['split_manifest_sha256']:
        raise ValueError('Run configuration/splits changed')
    for name,expected in provenance['files'].items():
        if digest(run/'code'/name)!=expected:raise ValueError(f'Frozen code changed: {name}')
    inputs=json.loads((run/'input_provenance.json').read_text())
    if digest(c['initial_checkpoint'])!=inputs['initial_checkpoint_sha256']:raise ValueError('Initial checkpoint changed')
    for relative,expected in inputs['files'].items():
        if digest(Path(c['coarse_run'])/relative)!=expected:raise ValueError(f'Input changed: {relative}')


def audit_test(run):
    split=json.loads((run/'split_manifest.json').read_text())['rows']['test']
    expected={r['patch_id'] for r in split}
    actual={int(p.stem) for p in (run/'test/metadata').glob('*.json')}
    if actual!=expected:raise ValueError('Test output coverage mismatch')
    checkpoint_hash=digest(run/'best_model.pth')
    for pid in expected:
        root=run/'test';meta=json.loads((root/'metadata'/f'{pid}.json').read_text())
        for folder,key in [('masks','mask_sha256'),('probabilities','probability_sha256')]:
            if digest(root/folder/f'{pid}.npy')!=meta[key]:raise ValueError(f'Corrupt output {pid}')
        mask=np.load(root/'masks'/f'{pid}.npy');prob=np.load(root/'probabilities'/f'{pid}.npy')
        if meta['refiner_checkpoint_sha256']!=checkpoint_hash or not np.array_equal(mask,prob>=.5):raise ValueError('Wrong checkpoint or probability threshold')
        if mask.shape!=(128,128) or not np.isfinite(prob).all() or np.any((prob<0)|(prob>1)):raise ValueError('Invalid native probabilities')
    save_json(run/'test/provenance_audit.json',dict(valid=True,patches=len(expected),completed_at=now()))


def execute(run,c,mode):
    validate_config(c)
    with lock_run(run):
        verify(run,c)
        state=dict(status='running',phase=mode,pid=os.getpid(),started_at=now(),smoke_test=c['max_samples'] is not None)
        save_json(run/'status.json',state)
        try:
            if mode in ('train','run'):
                train(run,c)
                gc.collect()
                if torch.cuda.is_available():torch.cuda.empty_cache()
            if mode in ('test','run'):
                test(run,c);audit_test(run)
            state.update(status='completed' if mode in ('test','run') else 'trained',completed_at=now())
        except BaseException as exc:
            state.update(status='failed',error=repr(exc),failed_at=now())
            raise
        finally:save_json(run/'status.json',state)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','train','test','run','verify'])
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--config',type=Path)
    args=parser.parse_args();run=args.run.resolve()
    if args.mode=='prepare':
        if not args.config:parser.error('--config is required for prepare')
        prepare(run,json.loads(args.config.read_text()))
    else:
        frozen=run/'code/scripts/run_segrefiner_hrnet.py'
        if Path(__file__).resolve()!=frozen.resolve():
            if not frozen.is_file():raise ValueError('Missing frozen runner')
            os.execv(sys.executable,[sys.executable,str(frozen),args.mode,'--run',str(run)])
        config=json.loads((run/'config.json').read_text())
        if args.mode=='verify':verify(run,config)
        else:execute(run,config,args.mode)


if __name__=='__main__':main()
