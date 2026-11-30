"""Frozen full-series U-TAE OOF queue, native metrics and export audits."""
import csv
import gc
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from parcel_hrnet.data import FOLDS
from parcel_hrnet.engine import digest,save_json
from scripts.run_hrnet import exclusive_lock,verify_sources,now
from scripts.run_unet2d import validate_oof_arrays
from parcel_unet2d.engine import setup
from .data import read,prepare_sequences,verify_sequences,datasets_for,make_loader
from .model import build_model
from .engine import run_epoch

METRICS=['iou','boundary_iou','precision','recall','ap','ar']


def prepare(root,project):
    root,project=Path(root),Path(project)
    if (root/'source_provenance.json').exists():verify_sources(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('New experiment directory required')
    root.mkdir(parents=True,exist_ok=True)
    c=dict(model='utae_parcel',dataset_root='/data/pastis',epochs=100,folds=[1,2,3,4,5],learning_rate=.001,
        batch_size=2,accumulation_steps=2,effective_batch_size=4,eval_batch_size=2,seed=1,num_workers=2,cpu_threads=4,device='cuda',precision='bf16',
        log_every=50,architecture=dict(encoder_widths=[64,64,64,128],decoder_widths=[32,32,64,128],out_conv=[32,3],
        str_conv_k=4,str_conv_s=2,str_conv_p=1,agg_mode='att_group',encoder_norm='group',n_head=16,d_model=256,d_k=4,pad_value=0,padding_mode='reflect'),
        temporal_mode='series',reference_date='2018-09-01',evaluate_train=False,augmentation=False,pretrained=False,
        display_temporal_mode='median',source_cache=str(root.parent/'hrnet_median_oof_20261031/inputs'),
        classes=dict(background=0,parcel=1,margin=2),ignore_index=19,selection='Highest full-validation binary parcel IoU',
        upstream='https://github.com/VSainteuf/utae-paps',test_usage='Held-out test fold only, after all training epochs')
    rows=read(Path(c['source_cache'])/'manifest.json')['rows']
    if len(rows)!=2433 or len({r['patch_id'] for r in rows})!=2433:raise ValueError('Complete2433patch inventory required')
    for name in ['parcel_utae','parcel_hrnet','parcel_unet2d','parcel_neurofixer','parcel_cascade','parcel_segrefiner','parcel_mixed','parcel_samrefiner','neurofixer','scripts','tests','configs']:
        shutil.copytree(project/name,root/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    templates=root/'code/reports/bce_edge_panel_fold5_20261111';templates.mkdir(parents=True)
    for name in ['generate_panel.py','generate_metrics.py']:shutil.copy2(project/'reports/bce_edge_panel_fold5_20261111'/name,templates/name)
    (root/'inputs').symlink_to(c['source_cache']);save_json(root/'config.json',c)
    save_json(root/'input_provenance.json',dict(median_manifest_sha256=digest(root/'inputs/manifest.json'),shared_targets_and_display_images=True,temporal_series_duplicated=False))
    save_json(root/'source_provenance.json',dict(created_at=now(),config_sha256=digest(root/'config.json'),
        files={str(p.relative_to(root/'code')):digest(p) for p in (root/'code').rglob('*') if p.is_file()}))
    verify_sources(root)


def audit_oof(root,c,write=True):
    root=Path(root);base=root/'coarse/official_out_of_fold';expected={};temporal_sha=digest(root/'temporal_inputs/manifest.json')
    verify_sequences(root,c)
    for split in c['folds']:
        data,manifest=datasets_for(root,c,split);train=read(root/f'training/fold_{split}/summary.json');test=read(root/f'test/fold_{split}/metrics.json')
        sha=digest(root/f'training/fold_{split}/best_checkpoint.pt')
        history=read(root/f'training/fold_{split}/history.json');best=max(history,key=lambda r:r['val']['iou'])
        if (train['epochs']!=c['epochs'] or len(history)!=c['epochs'] or train['best_epoch']!=best['epoch'] or test['best_epoch']!=best['epoch']
            or train['checkpoint_sha256']!=sha or test['checkpoint_sha256']!=sha or train['temporal_manifest_sha256']!=temporal_sha):raise ValueError('Incomplete/changed selected producer')
        for row in data['test'].rows:
            pid=row['patch_id']
            if pid in expected:raise ValueError('Duplicate held-out producer')
            expected[pid]=(split,row,sha,train['best_epoch'],manifest)
    for kind,ext in [('masks','npy'),('classes','npy'),('probabilities','npy'),('metadata','json')]:
        if {int(p.stem) for p in (base/kind).glob('*.'+ext)}!=set(expected):raise ValueError('OOF coverage mismatch: '+kind)
    for pid,(split,row,sha,epoch,manifest) in expected.items():
        m=read(base/f'metadata/{pid}.json')
        if (m['model']!='utae_parcel' or m['patch_id']!=pid or m['geographic_fold']!=row['fold'] or m['producer_fold']!=split or m['folds']!=FOLDS[split]
            or row['fold'] in FOLDS[split]['train']+FOLDS[split]['val'] or m['checkpoint_sha256']!=sha or m['epoch']!=epoch
            or m['normalization']!=manifest['normalization'] or m['temporal_mode']!='series' or m['source_dates']!=row['dates']
            or m['timestamp_count']!=len(row['dates']) or m['raw_sha256']!=row['raw_sha256'] or m['target_sha256']!=row['target_sha256']
            or m['temporal_manifest_sha256']!=temporal_sha or m['source_provenance_sha256']!=digest(root/'source_provenance.json')):raise ValueError('Invalid temporal OOF provenance')
        arrays={k:np.load(base/k/f'{pid}.npy',allow_pickle=False) for k in ['masks','classes','probabilities']}
        for k in arrays:
            if digest(base/k/f'{pid}.npy')!=m['artifacts_sha256'][k]:raise ValueError('Changed OOF array')
        target=np.load(root/f'inputs/targets/{pid}.npy',allow_pickle=False)
        if digest(root/f'inputs/targets/{pid}.npy')!=row['target_sha256']:raise ValueError('Target changed')
        validate_oof_arrays(arrays['masks'],arrays['classes'],arrays['probabilities'],target.shape)
    result=dict(valid=True,model='utae_parcel',patches=len(expected),producers=c['folds'],temporal_mode='series',temporal_manifest_sha256=temporal_sha,completed_at=now())
    if write:save_json(root/'coarse/provenance_audit.json',result)
    return result


def benchmark(root,c):
    setup(c);data,_=datasets_for(root,c,c['folds'][0])
    training_rows=data['train'].rows
    for d in data.values():d.rows=d.rows[:16]
    longest=max(training_rows,key=lambda r:r['shape'][0]);shortest=min(training_rows,key=lambda r:r['shape'][0])
    selected=[r for r in training_rows if r['patch_id'] not in [longest['patch_id'],shortest['patch_id']]][:14]
    data['train'].rows=selected+[longest,shortest]
    model=build_model(c).to(c['device']);optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'])
    before={n:p.detach().clone() for n,p in model.named_parameters() if n.startswith('out_conv')}
    torch.cuda.reset_peak_memory_stats();measurements=[]
    for epoch in [1,2]:measurements.append(run_epoch(model,make_loader(data['train'],c,True,torch.Generator().manual_seed(epoch)),c,optimizer=optimizer,epoch=epoch)[0])
    validation=run_epoch(model,make_loader(data['val'],c,False,torch.Generator()),c)[0]
    if not all(torch.isfinite(p).all() for p in model.parameters()) or not any(not torch.equal(before[n],p) for n,p in model.named_parameters() if n in before):raise ValueError('GPU preflight did not learn finite weights')
    estimates={}
    for split in c['folds']:
        full,_=datasets_for(root,c,split);estimates[str(split)]=c['epochs']*(len(full['train'])*measurements[-1]['seconds']/16+len(full['val'])*validation['seconds']/16)
    result=dict(valid=True,microbatch=c['batch_size'],accumulation=c['accumulation_steps'],parameters=sum(p.numel() for p in model.parameters()),
        peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,measurements=measurements,validation=validation,estimated_training_seconds=estimates,
        estimated_total_seconds=sum(estimates.values()),production_weights_reused=False,source_sha256=digest(root/'source_provenance.json'),temporal_manifest_sha256=digest(root/'temporal_inputs/manifest.json'))
    save_json(root/'benchmark.json',result);print('UTAE GPU PREFLIGHT',result,flush=True)


def summarize(root,c):
    root=Path(root);audit=audit_oof(root,c);folds={str(s):read(root/f'test/fold_{s}/metrics.json') for s in c['folds']}
    aggregate={k:dict(mean=float(np.mean([r['metrics'][k] for r in folds.values()])),std=float(np.std([r['metrics'][k] for r in folds.values()],ddof=1))) for k in METRICS}
    result=dict(status='completed',model='utae_parcel',temporal_mode='series',patches=audit['patches'],folds=folds,aggregate=aggregate,
        averaging='Unweighted5fold mean;sampleSDddof1',completed_at=now())
    save_json(root/'results.json',result)
    with (root/'metrics.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=['producer_split','test_fold',*METRICS]);w.writeheader()
        for s,r in folds.items():w.writerow(dict(producer_split=s,test_fold=r['test_fold'],**{k:r['metrics'][k] for k in METRICS}))
    text='# U-TAE de talhões — OOF temporal\n\nSequência completa de10bandas e datas;5splits oficiais;fundo/interior/margem;void19ignorado. Pesos selecionados pela IoU de validação.\n\n| Métrica | Média ± DP (%) |\n|---|---:|\n'
    for k,v in aggregate.items():text+=f'| {k} | {100*v["mean"]:.3f} ± {100*v["std"]:.3f} |\n'
    text+='\nA entrada temporal difere da mediana usada pelos segmentadores anteriores. Alvos, splits e métricas são os mesmos. Imagens medianas compartilhadas servem para exibição/refinadores, sem substituir as séries de treino.\n'
    (root/'README.md').write_text(text)
    files={str(p.relative_to(root)):digest(p) for folder in ['coarse','test','training','temporal_inputs'] for p in (root/folder).rglob('*') if p.is_file() and p.suffix in ['.json','.csv','.npy','.pt']}
    files.update({name:digest(root/name) for name in ['results.json','metrics.csv','README.md','config.json']})
    save_json(root/'completion.json',dict(status='completed',files=files,source_sha256=digest(root/'source_provenance.json'),completed_at=now()))


def run(root):
    root=Path(root);c=read(root/'config.json')
    with exclusive_lock(root/'controller.lock'):
        verify_sources(root)
        if (root/'completion.json').exists():
            proof=read(root/'completion.json')
            for rel,sha in proof['files'].items():
                if digest(root/rel)!=sha:raise ValueError('Completed output changed')
            return
        save_json(root/'status.json',dict(phase='temporal_inventory',updated_at=now()))
        prepare_sequences(root,c)
        if not (root/'benchmark.json').exists():
            save_json(root/'status.json',dict(phase='benchmark',updated_at=now()));benchmark(root,c)
        gc.collect();torch.cuda.empty_cache()
        proof=read(root/'benchmark.json')
        if not proof['valid'] or proof['source_sha256']!=digest(root/'source_provenance.json') or proof['temporal_manifest_sha256']!=digest(root/'temporal_inputs/manifest.json'):raise ValueError('GPU preflight identity changed')
        (root/'logs').mkdir(exist_ok=True)
        for split in c['folds']:
            if (root/f'test/fold_{split}/metrics.json').exists():continue
            while True:
                try:
                    with exclusive_lock(root/f'training/fold_{split}/fold.lock'):pass
                    break
                except BlockingIOError:
                    save_json(root/'status.json',dict(phase='waiting_existing_fold',split=split,updated_at=now()));time.sleep(30)
            if (root/f'test/fold_{split}/metrics.json').exists():continue
            command=[sys.executable,'-u',str(root/'code/scripts/run_utae_parcel.py'),'fold','--root',str(root),'--split',str(split)]
            with (root/f'logs/fold_{split}.log').open('a') as log:
                child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                save_json(root/'status.json',dict(phase='training',split=split,test_fold=FOLDS[split]['test'][0],child_pid=child.pid,updated_at=now()))
                if child.wait():raise RuntimeError(f'UTAE split{split} failed; see logs/fold_{split}.log')
        save_json(root/'status.json',dict(phase='final_audit',updated_at=now()));summarize(root,c)
        save_json(root/'status.json',dict(phase='completed',updated_at=now()))
