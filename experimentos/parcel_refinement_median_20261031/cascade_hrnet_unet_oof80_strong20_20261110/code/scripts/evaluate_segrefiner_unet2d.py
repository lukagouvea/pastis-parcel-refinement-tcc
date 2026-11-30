#!/usr/bin/env python3
"""Frozen, inference-only SegRefiner evaluation on U-Net2D geographic fold5."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import evaluate_segrefiner_hrnet as base

PRODUCER='U-Net2D'

def validate_unet_producer(row,meta,expected):
    base.validate_producer(row,meta,expected['checkpoint_sha256'])
    if (meta.get('model')!='unet2d' or meta['epoch']!=expected['best_epoch']
            or meta['source_provenance_sha256']!=expected['source_provenance_sha256']
            or meta['normalization']!=expected['normalization'] or meta['temporal_mode']!='median'):
        raise ValueError('Pinned U-Net2D producer1, validation-selected epoch and training-only normalization required')

def validate_unet_campaign(state,audit,c,source_sha):
    if (state['status']!='completed' or not audit['valid'] or audit['model']!='unet2d'
            or audit['patches']!=2433 or audit['producers']!=[1,2,3,4,5]
            or audit['source_provenance_sha256']!=source_sha or c['model']!='unet2d'
            or c['num_classes']!=3 or c['temporal_mode']!='median'):
        raise ValueError('Completed, audited U-Net2D OOF campaign required')

def verify(root):
    base.verify(root,producer=PRODUCER)
    proof=base.read(root/'producer_provenance.json');run=Path(proof['source_run'])
    for relative,sha in proof['files'].items():
        if base.digest(run/relative)!=sha:raise ValueError('U-Net2D producer provenance changed: '+relative)

def prepare(root,source,unet):
    if (root/'source_provenance.json').exists():verify(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('Evaluation destination must be empty')
    _,summary,checkpoint=base.selected_training(source)
    source_sha=base.digest(unet/'source_provenance.json')
    validate_unet_campaign(base.read(unet/'queue_status.json'),base.read(unet/'coarse/provenance_audit.json'),base.read(unet/'config.json'),source_sha)
    producer=base.read(unet/'training/fold_1/summary.json')
    if base.digest(unet/'training/fold_1/best_checkpoint.pt')!=producer['checkpoint_sha256']:raise ValueError('U-Net weights changed')
    split=base.read(unet/'training/fold_1/split_manifest.json')
    expected={**producer,'source_provenance_sha256':source_sha,'normalization':split['normalization']}
    splits=base.read(source/'split_manifest.json');rows=splits['test']
    base.validate_test_rows(rows,{r['patch_id'] for k in ('train','val') for r in splits[k]})
    if len(rows)!=496 or {r['patch_id'] for r in rows}!=set(split['patch_ids']['test']):raise ValueError('Exact common fold5 coverage required')
    c=base.read(source/'trials/long_60/config.json');c['coarse_run']=str(unet)
    base.verify_reference_files(c,base.read(source/'source_provenance.json'))
    files={'inputs/manifest.json':base.digest(unet/'inputs/manifest.json')}
    expected_inputs=base.read(source/'test_data_provenance.json')['files']
    for index,row in enumerate(rows):
        pid=row['patch_id'];rel=f'coarse/official_out_of_fold/metadata/{pid}.json';meta=base.read(unet/rel)
        validate_unet_producer(row,meta,expected);files[rel]=base.digest(unet/rel);arrays={}
        for kind in ('images','targets'):
            rel=f'inputs/{kind}/{pid}.npy';sha=base.digest(unet/rel)
            if sha!=expected_inputs[rel]:raise ValueError('Shared test input changed: '+rel)
            files[rel]=sha;arrays[kind]=np.load(unet/rel,allow_pickle=False)
        for kind in ('masks','classes','probabilities'):
            rel=f'coarse/official_out_of_fold/{kind}/{pid}.npy';sha=base.digest(unet/rel)
            if sha!=meta['artifacts_sha256'][kind]:raise ValueError('U-Net exported artifact changed')
            files[rel]=sha;arrays[kind]=np.load(unet/rel,allow_pickle=False)
        base.validate_arrays(arrays['images'],arrays['targets'],arrays['masks'],arrays['classes'],arrays['probabilities'])
        if (index+1)%100==0:print('VERIFIED TEST',index+1,'/',len(rows),flush=True)
    c.update(checkpoint=str(checkpoint),checkpoint_sha256=summary['best_checkpoint_sha256'],checkpoint_epoch=summary['best_epoch'],
             evaluation_fold=5,coarse_source=PRODUCER,training_performed=False,selection='pre-existing synthetic validation best checkpoint')
    root.mkdir(parents=True,exist_ok=True)
    shutil.copytree(source/'code',root/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ('evaluate_segrefiner_hrnet.py','evaluate_segrefiner_unet2d.py'):
        dest=root/'code/scripts'/name
        if dest.exists():raise ValueError('Refusing frozen source overwrite')
        shutil.copy2(Path(__file__).parent/name,dest)
    base.save(root/'config.json',c);base.save(root/'rows.json',rows)
    base.save(root/'data_provenance.json',dict(files=files,arrays_opened_only_for_fold=5))
    base.save(root/'model_provenance.json',dict(source_run=str(source),best_epoch=summary['best_epoch'],checkpoint_sha256=c['checkpoint_sha256'],training_summary_sha256=base.digest(source/'trials/long_60/summary.json')))
    names=('config.json','source_provenance.json','queue_status.json','coarse/provenance_audit.json','training/fold_1/summary.json','training/fold_1/split_manifest.json','training/fold_1/best_checkpoint.pt')
    base.save(root/'producer_provenance.json',dict(source_run=str(unet),files={n:base.digest(unet/n) for n in names},selected=expected))
    frozen={str(p.relative_to(root)):base.digest(p) for p in (root/'code').rglob('*') if p.is_file()}
    for n in ('config.json','rows.json','data_provenance.json','model_provenance.json','producer_provenance.json'):frozen[n]=base.digest(root/n)
    base.save(root/'source_provenance.json',dict(files=frozen,initial_checkpoint_sha256=base.digest(c['initial_checkpoint']),created_at=base.now()))
    base.save(root/'status.json',dict(status='prepared',patches=len(rows),evaluation_fold=5,training_performed=False))
    verify(root);print('PREPARED',len(rows),'fold5 patches; SegRefiner epoch',summary['best_epoch'],'U-Net epoch',producer['best_epoch'],flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('prepare','run','verify'))
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--source-run',type=Path);parser.add_argument('--unet-run',type=Path)
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if args.source_run is None or args.unet_run is None:parser.error('--source-run and --unet-run required')
        prepare(root,args.source_run.resolve(),args.unet_run.resolve());return
    script=root/'code/scripts/evaluate_segrefiner_unet2d.py'
    if Path(__file__).resolve()!=script:os.execv(sys.executable,[sys.executable,'-u',str(script),args.mode,'--root',str(root)])
    verify(root)
    if args.mode=='verify':
        if (root/'completion.json').exists():base.verify_outputs(root,producer=PRODUCER)
        return
    from scripts.run_hrnet import exclusive_lock
    with exclusive_lock(root/'evaluation.lock'):
        base.save(root/'status.json',dict(status='running',pid=os.getpid(),evaluation_fold=5,training_performed=False,updated_at=base.now()))
        try:
            result=base.evaluate(root,producer=PRODUCER);verify(root)
            base.save(root/'status.json',dict(status='completed',completed_at=base.now(),evaluation_fold=5,training_performed=False))
            print('RESULT',dict(iou=result['metrics']['refined']['iou'],ap50_own=result['primary_ap50_own'],patches=result['patches']),flush=True)
        except BaseException as exc:
            base.save(root/'status.json',dict(status='failed',error=repr(exc),updated_at=base.now()));raise

if __name__=='__main__':main()
