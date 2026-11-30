#!/usr/bin/env python3
"""Five official rotations: reuse split1 and run four independent two-stage refiners."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
from parcel_hrnet.engine import digest,save_json
from parcel_cascade import agnostic as a
from parcel_cascade.folds import fold_spec
from parcel_mixed import producer_training as mixed
from parcel_mixed import producer_campaign as audit


def now():return datetime.now(timezone.utc).isoformat()


def build_queue(root):
    script=root/'code/scripts/run_cascade_cross_validation.py'
    queue=[]
    for split in range(2,6):
        for mode in ['synthetic_prepare','synthetic_preflight','synthetic_train','mixed_prepare','mixed_run']:
            queue.append(dict(name=f'split_{split}_{mode}',command=[sys.executable,'-u',str(script),mode,'--root',str(root),'--split',str(split)]))
    queue.append(dict(name='summary',command=[sys.executable,'-u',str(script),'summary','--root',str(root)]))
    return queue


def freeze_code(source,destination):
    for name in ['parcel_cascade','parcel_segrefiner','parcel_hrnet','parcel_unet2d','parcel_mixed','scripts','tests','configs']:
        shutil.copytree(source/name,destination/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))


def verify(root):
    proof=a.read(root/'source_provenance.json')
    for relative,sha in proof['files'].items():
        if digest(root/relative)!=sha:raise ValueError('Frozen CV source changed: '+relative)
    for path,sha in proof['reused_artifacts'].items():
        if digest(path)!=sha:raise ValueError('Reused split1 artifact changed: '+path)
    return a.read(root/'config.json')


def pin_reused_artifacts(reference,source):
    paths=[reference/'source_provenance.json',reference/'training/completion.json',
           reference/'training/best_model.pth',source/'training/completion.json',source/'training/best_model.pth']
    paths += [reference/f'test/{p}/completion.json' for p in ['hrnet','unet2d']]
    if (reference/'completion.json').exists():
        audit.verify_seal(reference,reference)
        paths.append(reference/'completion.json')
    return {str(p):digest(p) for p in paths}


def prepare(root,reference):
    if (root/'source_provenance.json').exists():
        c=verify(root)
        if Path(c['reference'])!=reference:raise ValueError('CV reference changed')
        return
    if root.exists() and any(root.iterdir()):raise ValueError('New CV directory must be empty')
    baseline=mixed.verify_training(reference)
    for producer in ['hrnet','unet2d']:mixed.verify_test(reference,producer)
    old=a.read(reference/'config.json');c=old['training']
    if (c.get('split_id',1)!=1 or c.get('loss')!='bce_edge' or c.get('real_only',False)
            or old['mixture_ratio']!=dict(real=.8,synthetic_strong=.2)
            or c['conditional_real_producer_probability']!=dict(hrnet=.5,unet2d=.5)
            or not baseline['warm_start_verified']):raise ValueError('Completed winning split1 mixed protocol required')
    source=Path(c['warm_start']).parents[1]
    synthetic=a.verify_training(source)
    if synthetic['best_checkpoint_sha256']!=baseline['warm_start_sha256']:raise ValueError('Original synthetic initialization mismatch')
    manifests={p:a.read(Path(cache)/'inputs/manifest.json')['rows'] for p,cache in old['producers'].items()}
    rows=manifests['unet2d']
    if len(rows)!=2433 or len({r['patch_id'] for r in rows})!=2433:raise ValueError('Complete unique PASTIS inventory required')
    if {r['patch_id'] for r in manifests['hrnet']}!={r['patch_id'] for r in rows}:raise ValueError('Producer inventories differ')
    if shutil.disk_usage(root.parent).free<35*2**30:raise OSError('35 GiB free required for four resumable two-stage splits')
    root.mkdir(parents=True,exist_ok=True)
    settings=dict(reference=str(reference),synthetic_reference=str(source),producers=old['producers'],
        synthetic_template=a.read(source/'config.json'),mixed_template=old,
        splits={str(i):fold_spec(i) for i in range(1,6)},reused_split=1,remaining_splits=[2,3,4,5],
        existing_oof_authorized=True,indirect_test_fold_dependency=True,independent_outer_test=False,
        created_at=now())
    save_json(root/'config.json',settings)
    save_json(root/'rows.json',rows)
    freeze_code(ROOT,root/'code')
    save_json(root/'queue.json',build_queue(root))
    files={str(p.relative_to(root)):digest(p) for p in (root/'code').rglob('*') if p.is_file()}
    files.update({name:digest(root/name) for name in ['config.json','rows.json','queue.json']})
    save_json(root/'source_provenance.json',dict(files=files,reused_artifacts=pin_reused_artifacts(reference,source),created_at=now()))
    save_json(root/'prepared.json',dict(reused_split=1,reused_test_fold=5,new_splits=[2,3,4,5],
        per_split={str(i):{k:sum(r['fold'] in f for r in rows) for k,f in fold_spec(i).items()} for i in range(1,6)},
        synthetic_epochs_per_new_split=60,mixed_max_epochs=30,mixed_patience=6,
        existing_oof_reused=True,producers_retrained=False))
    verify(root)
    print('CV PREPARED',a.read(root/'prepared.json'),flush=True)


def split_paths(root,split):
    if type(split) is not int or split not in range(2,6):raise ValueError('Only remaining splits2–5 may train')
    base=root/f'splits/split_{split}'
    return base/'synthetic',base/'mixed'


def prepare_synthetic(root,split):
    settings=verify(root);destination,_=split_paths(root,split)
    if (destination/'source_provenance.json').exists():a.verify_campaign(destination);return
    if destination.exists() and any(destination.iterdir()):raise ValueError('Incomplete synthetic preparation; preserve and inspect before retry')
    template=settings['synthetic_template'];c=template['base_config'].copy()
    c.update(split_id=split,loss='bce')
    folds=fold_spec(split)
    splits={key:[{k:r[k] for k in ['patch_id','fold','dates']} for r in a.read(root/'rows.json') if r['fold'] in allowed] for key,allowed in folds.items()}
    a.validate_splits(splits,split)
    destination.mkdir(parents=True,exist_ok=True)
    save_json(destination/'config.json',dict(base_config=c,selection_metric='mean_iou_boundary_iou',
        validation_seed=template['validation_seed'],stress_seed=template['stress_seed'],validation_identity_probability=.05))
    save_json(destination/'split_manifest.json',splits)
    cache=Path(c['coarse_run'])
    files={f'inputs/{kind}/{r["patch_id"]}.npy':digest(cache/f'inputs/{kind}/{r["patch_id"]}.npy')
        for r in splits['train']+splits['val'] for kind in ['images','targets']}
    save_json(destination/'input_provenance.json',dict(files=files,producer_predictions_accessed=False))
    from parcel_segrefiner.synthetic_v2_data import prepare_banks
    prepare_banks(destination)
    freeze_code(root/'code',destination/'code')
    frozen={str(p.relative_to(destination)):digest(p) for folder in ['code','validation_bank','stress_bank'] for p in (destination/folder).rglob('*') if p.is_file()}
    frozen.update({name:digest(destination/name) for name in ['config.json','split_manifest.json','input_provenance.json']})
    initial_sha=digest(c['initial_checkpoint'])
    if initial_sha!=a.read(Path(settings['synthetic_reference'])/'source_provenance.json')['initial_checkpoint_sha256']:
        raise ValueError('Original upstream checkpoint changed')
    save_json(destination/'source_provenance.json',dict(files=frozen,initial_checkpoint_sha256=initial_sha,
        cached_image_manifest_sha256=digest(cache/'inputs/manifest.json'),parent_cv_sha256=digest(root/'source_provenance.json')))
    a.verify_campaign(destination)
    save_json(destination/'prepared.json',dict(split_id=split,folds=folds,counts={k:len(v) for k,v in splits.items()},
        epochs=60,coarses_per_patch=4,producer_predictions_accessed=False))
    print('SYNTHETIC PREPARED',a.read(destination/'prepared.json'),flush=True)


def prepare_mixed(root,split):
    settings=verify(root);source,destination=split_paths(root,split)
    a.verify_training(source)
    request=dict(initialization='synthetic',split_id=split,cascade_source=str(source),
        producers=settings['producers'],existing_oof_authorized=True,loss='bce_edge',epochs=30,patience=6,learning_rate=2.25e-5)
    from scripts.run_cascade_mixed_producers import prepare as prepare_case
    prepare_case(destination,request)


def aggregate_results(results,rows):
    if set(results)!=set(range(1,6)):raise ValueError('All five completed split results required')
    expected={r['patch_id'] for r in rows};summary={}
    keys=['iou','boundary_iou','precision','recall','ap','ar']
    for producer in ['hrnet','unet2d']:
        coverage=[]
        for split,case in results.items():
            ids=case['patch_ids'];r=case['tests'][producer]
            if r['patches']!=len(ids) or len(set(ids))!=len(ids) or r.get('evaluation_fold',fold_spec(split)['test'][0])!=fold_spec(split)['test'][0]:
                raise ValueError('Completed test coverage/fold mismatch')
            coverage+=ids
        if len(coverage)!=len(expected) or set(coverage)!=expected:raise ValueError('Each PASTIS patch must occur in test exactly once')
        values={}
        for side in ['coarse','refined']:
            values[side]={k:dict(mean=float(np.mean([results[i]['tests'][producer]['metrics'][side][k] for i in range(1,6)])),
                std=float(np.std([results[i]['tests'][producer]['metrics'][side][k] for i in range(1,6)],ddof=1))) for k in keys}
        values['paired_gains']={k:dict(mean=float(np.mean([results[i]['tests'][producer]['metrics']['refined'][k]-results[i]['tests'][producer]['metrics']['coarse'][k] for i in range(1,6)])),
            std=float(np.std([results[i]['tests'][producer]['metrics']['refined'][k]-results[i]['tests'][producer]['metrics']['coarse'][k] for i in range(1,6)],ddof=1))) for k in keys}
        values['patches']=len(coverage);summary[producer]=values
    return summary


def summarize(root):
    settings=verify(root);cases={}
    for split in range(1,6):
        run=Path(settings['reference']) if split==1 else split_paths(root,split)[1]
        train=mixed.verify_training(run);tests={p:mixed.verify_test(run,p) for p in ['hrnet','unet2d']}
        a.validate_splits(a.read(run/'split_manifest.json'),split)
        rows=a.read(run/'split_manifest.json')['test']
        cases[split]=dict(root=str(run),training=train,tests=tests,patch_ids=[r['patch_id'] for r in rows],reused=split==1)
    aggregate=aggregate_results(cases,a.read(root/'rows.json'))
    save_json(root/'summary.json',dict(status='completed',folds=cases,aggregate=aggregate,
        averaging='Unweighted five-fold mean and sample standard deviation; paired gains by fold',
        independent_outer_test=False,completed_at=now()))
    lines=['# Cascade 80/20 BCE+Edge: validação cruzada','',
        'Cinco divisões oficiais. Split1 reaproveitado; quatro pré-treinos sintéticos independentes de60épocas, seguidos de ajuste80/20. OOF existente reutilizado: dependências indiretas dos folds de teste permanecem; não é validação externa independente.','',
        '| Produtor | Métrica (%) | Antes, média ± DP | Depois, média ± DP | Ganho pareado (p.p.) |','|---|---|---:|---:|---:|']
    for producer,metrics in aggregate.items():
        for key in ['iou','boundary_iou','precision','recall','ap','ar']:
            cells=[]
            for side in ['coarse','refined','paired_gains']:
                v=metrics[side][key];cells.append(f'{100*v["mean"]:.3f} ± {100*v["std"]:.3f}')
            lines.append(f'| {producer} | {key} | '+' | '.join(cells)+' |')
    lines+=['','AP50 com confiança própria. Médias e desvios entre folds; resultados brutos, confiança auxiliar e alterações de pixels disponíveis em summary.json.']
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    audit.seal_outputs(root,root,extras=['summary.json','README.md'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','verify','run','synthetic_prepare','synthetic_preflight','synthetic_train','mixed_prepare','mixed_run','summary'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--reference',type=Path);parser.add_argument('--split',type=int)
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if args.reference is None:parser.error('--reference required')
        prepare(root,args.reference.resolve());return
    verify(root)
    if args.mode=='verify':return
    from scripts.run_hrnet import exclusive_lock
    from scripts.run_temporal_median_experiment import run_stages
    if args.mode=='run':
        with exclusive_lock(root/'controller.lock'):run_stages(root,a.read(root/'queue.json'))
        return
    if args.mode=='summary':summarize(root);return
    source,destination=split_paths(root,args.split)
    if args.mode=='synthetic_prepare':prepare_synthetic(root,args.split)
    elif args.mode=='synthetic_preflight':
        from scripts.run_cascade_agnostic import preflight
        with exclusive_lock(root/'gpu_execution.lock'):preflight(source)
    elif args.mode=='synthetic_train':
        from scripts.run_cascade_agnostic import validate_preflight
        validate_preflight(source)
        with exclusive_lock(root/'gpu_execution.lock'):a.train(source)
    elif args.mode=='mixed_prepare':prepare_mixed(root,args.split)
    elif args.mode=='mixed_run':
        from scripts.run_cascade_mixed_producers import verify as verify_case
        verify_case(destination)
        with exclusive_lock(root/'gpu_execution.lock'):run_stages(destination,a.read(destination/'queue.json'))


if __name__=='__main__':main()
