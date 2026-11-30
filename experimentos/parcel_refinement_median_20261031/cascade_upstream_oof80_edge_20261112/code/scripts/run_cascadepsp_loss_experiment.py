#!/usr/bin/env python3
"""Frozen paired CascadePSP loss screen followed by full winners and final test."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from parcel_hrnet.engine import digest,save_json
from parcel_segrefiner.pilot import select_validation_subset
from parcel_cascade.losses import LOSSES
from parcel_cascade.engine import preflight,train_candidate,final_test
from parcel_cascade.pipeline import candidates,select_campaign,selected_candidate,stages
from scripts.run_hrnet import exclusive_lock
from scripts.run_temporal_median_experiment import run_stages,now


def verify(root):
    proof=json.loads((root/'source_provenance.json').read_text())
    for relative,expected in proof['files'].items():
        if digest(root/relative)!=expected:raise ValueError('Frozen Cascade source/config changed: '+relative)
    settings=json.loads((root/'config.json').read_text())
    if digest(settings['initial_checkpoint'])!=proof['initial_checkpoint_sha256']:raise ValueError('Pretrained Cascade weights changed')
    inputs=json.loads((root/'input_provenance.json').read_text())
    for relative,expected in inputs['files'].items():
        if digest(Path(settings['coarse_run'])/relative)!=expected:raise ValueError('Training/validation input changed: '+relative)


def prepare(root,settings):
    if set(settings['inputs'])!={'rgb','10bands'} or len(settings['inputs'])!=2:raise ValueError('Paired RGB/ten-band inputs required')
    if len(set(settings['losses']))!=len(settings['losses']) or not settings['losses'] or set(settings['losses'])-set(LOSSES):raise ValueError('Invalid loss list')
    if settings['selection_scope']!='per_input':raise ValueError('User requested one winner per input')
    if settings['pilot_epochs']!=3 and not settings.get('smoke_test'):raise ValueError('Production pilot must have three epochs')
    if settings['full_epochs']<1 or settings['training']['batch_size']<1:raise ValueError('Positive epoch/batch settings required')
    source=Path(settings['source_training_run'])
    previous=json.loads((source/'input_provenance.json').read_text());base=json.loads((source/'config.json').read_text())
    if base['temporal_mode']!='median' or json.loads((source/'status.json').read_text())['status']!='completed':raise ValueError('Completed median reference required')
    original=json.loads((source/'split_manifest.json').read_text())['rows']
    if any(r['fold'] not in (1,2,3) for r in original['train']) or any(r['fold']!=4 for r in original['val']) or any(r['fold']!=5 for r in original['test']):raise ValueError('Wrong geographic split')
    splits=dict(train=original['train'],val_full=original['val'],test=original['test'],
                val_subset=select_validation_subset(original['val'],settings['validation_subset_size'],settings['training']['seed']))
    ids={key:{r['patch_id'] for r in splits[key]} for key in ('train','val_full','test')}
    if any(ids[a]&ids[b] for a,b in (('train','val_full'),('train','test'),('val_full','test'))):raise ValueError('Geographic overlap')
    settings={**settings,'coarse_run':base['coarse_run']}
    if (root/'config.json').exists():
        if json.loads((root/'config.json').read_text())!=settings:raise ValueError('Existing experiment configuration differs')
        verify(root);return
    files={};test_files={}
    for split in ('train','val','test'):
        for row in original[split]:
            pid=row['patch_id']
            for relative in (f'inputs/images/{pid}.npy',f'inputs/targets/{pid}.npy',f'coarse/official_out_of_fold/masks/{pid}.npy',
                             f'coarse/official_out_of_fold/probabilities/{pid}.npy',f'coarse/official_out_of_fold/metadata/{pid}.json'):
                expected=previous['files'][relative]
                if split=='test':test_files[relative]=expected
                else:
                    if digest(Path(base['coarse_run'])/relative)!=expected:raise ValueError('Reference input changed: '+relative)
                    files[relative]=expected
    root.mkdir(parents=True,exist_ok=True)
    for name in ('parcel_cascade','parcel_segrefiner','parcel_hrnet','scripts','tests','configs'):
        shutil.copytree(ROOT/name,root/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    save_json(root/'config.json',settings);save_json(root/'split_manifest.json',splits)
    save_json(root/'input_provenance.json',dict(files=files,test_arrays_accessed=False,reference_provenance_sha256=digest(source/'source_provenance.json')))
    save_json(root/'test_input_provenance.json',dict(files=test_files,arrays_verified_only_at_final_test=True))
    queue=stages(root,settings);save_json(root/'queue.json',queue)
    frozen={str(p.relative_to(root)):digest(p) for p in (root/'code').rglob('*') if p.is_file()}
    for file in ('config.json','split_manifest.json','input_provenance.json','test_input_provenance.json','queue.json'):frozen[file]=digest(root/file)
    save_json(root/'source_provenance.json',dict(created_at=now(),files=frozen,initial_checkpoint_sha256=digest(settings['initial_checkpoint'])))
    save_json(root/'pipeline_status.json',dict(status='prepared',stages_sha256=hashlib.sha256(json.dumps(queue,sort_keys=True).encode()).hexdigest(),
              jobs=[dict(name=s['name'],status='queued') for s in queue],created_at=now()))
    print('Prepared Cascade experiment:',len(candidates(settings)),'trials; counts=',{k:len(v) for k,v in splits.items()},flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','verify','preflight','trial','select','full','test'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--config',type=Path)
    parser.add_argument('--candidate');parser.add_argument('--input',choices=['rgb','10bands'])
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if not args.config:parser.error('--config is required')
        prepare(root,json.loads(args.config.read_text()));return
    frozen=root/'code/scripts/run_cascadepsp_loss_experiment.py'
    if Path(__file__).resolve()!=frozen.resolve():
        command=[sys.executable,str(frozen),args.mode,'--root',str(root)]
        if args.candidate:command+=['--candidate',args.candidate]
        if args.input:command+=['--input',args.input]
        os.execv(sys.executable,command)
    verify(root);settings=json.loads((root/'config.json').read_text())
    if args.mode=='verify':return
    if args.mode=='run':
        run_stages(root,json.loads((root/'queue.json').read_text()));return
    with exclusive_lock(root/(args.mode+'_'+(args.candidate or args.input or 'all')+'.lock')):
        if args.mode=='preflight':preflight(root);return
        if not json.loads((root/'preflight.json').read_text())['valid']:raise ValueError('A passing GPU preflight is required')
        if args.mode=='trial':
            selected=[r for r in candidates(settings) if r['name']==args.candidate]
            if len(selected)!=1:parser.error('Unknown prepared candidate')
            train_candidate(root,selected[0]);return
        if args.mode=='select':select_campaign(root);return
        candidate=selected_candidate(root,args.input)
        if args.mode=='full':train_candidate(root,candidate,full=True)
        if args.mode=='test':
            final_test(root,candidate)
            tests={}
            for selected in json.loads((root/'selection.json').read_text())['winners']:
                path=root/'full'/selected['name']/'test/metrics.json'
                if path.exists():tests[selected['input']]=json.loads(path.read_text())
            save_json(root/'final_results.json',dict(test_metrics=tests,completed_inputs=sorted(tests),selection_source='validation_only'))


if __name__=='__main__':main()
