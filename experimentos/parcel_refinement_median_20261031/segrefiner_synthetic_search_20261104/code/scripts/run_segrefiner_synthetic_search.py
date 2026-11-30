#!/usr/bin/env python3
"""Frozen validation-only synthetic SegRefiner search and real GPU preflight."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from parcel_hrnet.engine import digest,save_json
from parcel_segrefiner.pilot import pilot_split
from parcel_segrefiner.synthetic_search import (search_candidates,trial_config,validate_splits,make_dataset,
    run_trial,validate_preflight_certificate,verify_trial_outputs,make_preflight_loader)
from parcel_segrefiner.model import SegRefinerLR
from parcel_segrefiner.legacy_optimization import build_optimizer,configure_stage,DenoisingLoss
from parcel_segrefiner.training import train_epoch,validate_config
from scripts.run_hrnet import exclusive_lock
from scripts.run_temporal_median_experiment import run_stages


def now():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text())


def verify(root):
    proof=read(root/'source_provenance.json')
    for relative,expected in proof['files'].items():
        if digest(root/relative)!=expected:raise ValueError(f'Frozen synthetic search changed: {relative}')
    inputs=read(root/'input_provenance.json')
    if digest(inputs['initial_checkpoint'])!=inputs['initial_checkpoint_sha256']:raise ValueError('Original initialization changed')
    for relative,expected in inputs['files'].items():
        if digest(Path(inputs['coarse_run'])/relative)!=expected:raise ValueError(f'Synthetic search input changed: {relative}')
    validate_splits(read(root/'split_manifest.json'))


def require_preflight(root):
    settings=read(root/'search_config.json');inputs=read(root/'input_provenance.json')
    validate_preflight_certificate(read(root/'gpu_preflight.json'),digest(root/'source_provenance.json'),
                                    inputs['initial_checkpoint_sha256'],search_candidates(settings))


def prepare(root,settings):
    if settings['image_channels']!=[3,10]:raise ValueError('This paired GPU search requires channels [3,10] in this order')
    candidates=search_candidates(settings)
    if (root/'search_config.json').exists():
        existing=read(root/'search_config.json')
        if existing['requested_settings']!=settings:raise ValueError('Existing search has different settings')
        verify(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('Destination must be empty')
    source=Path(settings['source_training_run']).resolve()
    base=read(source/'config.json');validate_config(base)
    if not (source/'training_summary.json').is_file():raise ValueError('Completed synthetic reference required')
    if base.get('training_source')!='synthetic' or base.get('temporal_mode')!='median' or base['max_samples'] is not None:
        raise ValueError('Full median synthetic reference required')
    if base['splits']!=dict(train=[1,2,3],val=[4],test=[5]):raise ValueError('Fixed geographic split required')
    source_proof=read(source/'source_provenance.json')
    if digest(source/'config.json')!=source_proof['config_sha256'] or digest(source/'split_manifest.json')!=source_proof['split_manifest_sha256']:
        raise ValueError('Reference configuration or splits changed')
    for relative,expected in source_proof['files'].items():
        if digest(source/'code'/relative)!=expected:raise ValueError(f'Original reference code changed: {relative}')
    previous=read(source/'input_provenance.json')
    if digest(base['initial_checkpoint'])!=previous['initial_checkpoint_sha256']:
        raise ValueError('Must restart from original LR weights')
    splits=pilot_split(read(source/'split_manifest.json'),settings['validation_subset_size'],base['seed']);validate_splits(splits)
    config={**settings,'requested_settings':settings,'base_config':base,'source_training_run':str(source)}
    for candidate in candidates:trial_config(config,candidate)
    files={}
    for row in splits['train']+splits['val_full']:
        pid=row['patch_id']
        for relative in (f'inputs/images/{pid}.npy',f'inputs/targets/{pid}.npy',f'coarse/official_out_of_fold/masks/{pid}.npy',
                         f'coarse/official_out_of_fold/probabilities/{pid}.npy',f'coarse/official_out_of_fold/metadata/{pid}.json'):
            expected=previous['files'][relative]
            if digest(Path(base['coarse_run'])/relative)!=expected:raise ValueError(f'Input changed: {relative}')
            files[relative]=expected
    root.mkdir(parents=True,exist_ok=True)
    for name in ('parcel_segrefiner','parcel_hrnet','scripts','tests','configs'):
        shutil.copytree(ROOT/name,root/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    save_json(root/'search_config.json',config);save_json(root/'split_manifest.json',splits)
    save_json(root/'input_provenance.json',dict(coarse_run=base['coarse_run'],files=files,initial_checkpoint=base['initial_checkpoint'],
              initial_checkpoint_sha256=previous['initial_checkpoint_sha256'],reference_source_sha256=digest(source/'source_provenance.json'),test_arrays_accessed=False))
    runner=root/'code/scripts/run_segrefiner_synthetic_search.py'
    queue=[dict(name='gpu_preflight',command=[sys.executable,'-u',str(runner),'preflight','--root',str(root)])]
    queue.extend(dict(name=c['name'],command=[sys.executable,'-u',str(runner),'trial','--root',str(root),'--candidate',c['name']]) for c in candidates)
    save_json(root/'queue.json',queue)
    proof={str(path.relative_to(root)):digest(path) for path in (root/'code').rglob('*') if path.is_file()}
    for name in ('search_config.json','split_manifest.json','input_provenance.json','queue.json'):proof[name]=digest(root/name)
    save_json(root/'source_provenance.json',dict(created_at=now(),files=proof))
    save_json(root/'prepared.json',dict(candidates=candidates,epochs_per_candidate=settings['epochs_per_candidate'],
              training_samples_per_epoch=len(splits['train'])*base['synthetic_repeats'],train_patches=len(splits['train']),
              validation_subset_patches=len(splits['val_subset']),validation_full_patches=len(splits['val_full']),test_evaluated=False))
    print(f'Prepared {len(candidates)} synthetic candidates with {settings["epochs_per_candidate"]} epochs each',flush=True)


def preflight(root):
    if (root/'gpu_preflight.json').exists():
        existing=read(root/'gpu_preflight.json')
        if existing.get('status')=='passed':require_preflight(root);return
    if not torch.cuda.is_available():raise RuntimeError('CUDA preflight required')
    settings=read(root/'search_config.json');candidates=search_candidates(settings);splits=read(root/'split_manifest.json')
    base=settings['base_config'];torch.set_num_threads(base['cpu_threads'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    val=next(row for row in splits['val_subset'] if row['coarse_area']>=512)
    train_rows=[row for row in splits['train'] if row['coarse_area']>=512][:base['batch_size']]
    if len(train_rows)!=base['batch_size']:raise ValueError('Insufficient training patches for GPU preflight')
    proof=dict(status='running',source_provenance_sha256=digest(root/'source_provenance.json'),
               initial_checkpoint_sha256=digest(base['initial_checkpoint']),candidates=candidates,variants={},
               rgb_ten_band_equivalent=False,test_evaluated=False,train_patch_ids=[r['patch_id'] for r in train_rows],
               validation_patch_id=val['patch_id'],started_at=now())
    save_json(root/'gpu_preflight.json',proof)
    reference_logits=None;reference_mask=None;reference_probability=None
    for candidate in candidates:
        c=trial_config(settings,candidate)
        random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed'])
        model=SegRefinerLR(c['initial_checkpoint'],'cuda',c['model_size'],c['pad_width'],image_channels=c['image_channels'])
        data=make_dataset([val],c);sample=data.native(0);cropped=data[0]
        image=cropped['image'][None].cuda();coarse=cropped['coarse_mask'][None].float().cuda()
        if reference_logits is None or c['image_channels']==10:
            logits=[]
            with torch.inference_mode():
                for step in range(6):
                    logits.append(model.denoise_model(torch.cat((image,coarse),1),torch.tensor([step],device='cuda')).cpu())
                mask,probability=model.refine(sample['image'],sample['coarse_mask'].numpy(),seed=c['seed']+val['patch_id'])
            if c['image_channels']==3 and reference_logits is None:
                reference_logits=logits;reference_mask=mask;reference_probability=probability
            elif c['image_channels']==10:
                if reference_logits is None:raise ValueError('RGB must precede ten bands in the preflight')
                for a,b in zip(logits,reference_logits):torch.testing.assert_close(a,b,atol=2e-4,rtol=2e-4)
                np.testing.assert_array_equal(mask,reference_mask)
                np.testing.assert_allclose(probability,reference_probability,atol=2e-4,rtol=2e-4)
                proof['rgb_ten_band_equivalent']=True
            del logits
        del image,coarse
        configure_stage(model,'decoder')
        optimizer=build_optimizer(model,c['learning_rate'],c['encoder_learning_rate'],0.,optimizer=c['optimizer'])
        scaler=torch.amp.GradScaler('cuda',enabled=c['amp'])
        loss_fn=DenoisingLoss(0.).cuda()
        loader=make_preflight_loader(train_rows,c)
        output_weight=next(p for name,p in model.denoise_model.named_parameters() if name.startswith('out.') and p.ndim>=2)
        before=output_weight.detach().clone();layer=model.denoise_model.input_blocks[0][0]
        extra=layer.extra_weight.detach().clone() if c['image_channels']==10 else None
        buffers={k:v.detach().clone() for k,v in layer.named_buffers()}
        torch.cuda.reset_peak_memory_stats();started=time.monotonic()
        with SummaryWriter(str(root/'tensorboard/preflight'/candidate['name'])) as writer:
            metrics,_=train_epoch(model,loader,optimizer,scaler,loss_fn,c,1,writer,0)
        torch.cuda.synchronize()
        result=dict(finite=bool(np.isfinite(metrics['loss'])),loss=metrics['loss'],
                    parameter_update_l1=(output_weight-before).detach().abs().sum().item(),seconds=time.monotonic()-started,
                    peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,optimizer=c['optimizer'],image_channels=c['image_channels'],
                    extra_band_updates=[] if extra is None else (layer.extra_weight-extra).abs().sum((0,2,3)).detach().cpu().tolist(),
                    original_buffers_unchanged=all(torch.equal(v,dict(layer.named_buffers())[k]) for k,v in buffers.items()))
        proof['variants'][candidate['name']]=result;save_json(root/'gpu_preflight.json',proof)
        print('PREFLIGHT',candidate['name'],json.dumps(result),flush=True)
        del model,optimizer,scaler,loss_fn,loader,output_weight,before,layer,extra,buffers,data,sample,cropped
        gc.collect();torch.cuda.empty_cache()
    proof.update(status='passed',completed_at=now())
    validate_preflight_certificate(proof,digest(root/'source_provenance.json'),digest(base['initial_checkpoint']),candidates)
    save_json(root/'gpu_preflight.json',proof)


def consolidate(root):
    settings=read(root/'search_config.json');results=[]
    for candidate in search_candidates(settings):
        path=root/candidate['name']/'summary.json'
        if path.exists() and (root/candidate['name']/'completion.json').exists():
            result=read(path)
            verify_trial_outputs(root/candidate['name'],result)
            results.append(result)
    if results:
        reference=results[0]['validation']['coarse']
        for result in results:
            for key in ('iou','ap','ar','patches','valid_pixels'):
                if not np.isclose(result['validation']['coarse'][key],reference[key],rtol=0,atol=1e-12):
                    raise ValueError('Candidates did not evaluate identical validation patches')
    ranked=sorted(results,key=lambda r:(-r['full_ap50_hrnet'],-r['validation']['refined']['iou'],r['candidate']['name']))
    save_json(root/'summary.json',dict(partial=len(results)<len(search_candidates(settings)),results=ranked,
              selection='Best proxy checkpoint per candidate, ranked on full-validation AP50 with HRNet scores',test_evaluated=False,updated_at=now()))
    lines=['# SegRefiner: triagem sintética RGB/dez bandas, LR e otimizador','',
           f'Candidatos concluídos: {len(results)}/{len(search_candidates(settings))}. Validação completa, sem teste.','',
           '| Candidato | Melhor época | AP50 HRNet score (%) | AP50 próprio (%) | IoU (%) | Boundary IoU (%) |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for result in ranked:
        m=result['validation']['refined']
        lines.append(f'| {result["candidate"]["name"]} | {result["best_epoch"]} | {100*result["full_ap50_hrnet"]:.3f} | {100*m["ap"]:.3f} | {100*m["iou"]:.3f} | {100*m["boundary_iou"]:.3f} |')
    (root/'README.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','verify','preflight','trial','run'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--config',type=Path);parser.add_argument('--candidate')
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if not args.config:parser.error('--config required')
        prepare(root,read(args.config));return
    frozen=root/'code/scripts/run_segrefiner_synthetic_search.py'
    if Path(__file__).resolve()!=frozen.resolve():
        command=[sys.executable,str(frozen),args.mode,'--root',str(root)]
        if args.candidate:command+=['--candidate',args.candidate]
        os.execv(sys.executable,command)
    verify(root)
    if args.mode=='preflight':
        with exclusive_lock(root/'preflight.lock'):preflight(root)
    elif args.mode=='verify':
        for candidate in search_candidates(read(root/'search_config.json')):
            directory=root/candidate['name']
            if (directory/'completion.json').exists():verify_trial_outputs(directory,read(directory/'summary.json'))
    elif args.mode=='trial':
        require_preflight(root)
        if not args.candidate:parser.error('--candidate required')
        if args.candidate not in {c['name'] for c in search_candidates(read(root/'search_config.json'))}:parser.error('Unprepared candidate')
        with exclusive_lock(root/'gpu_trial.lock'):
            with exclusive_lock(root/f'{args.candidate}.lock'):run_trial(root,args.candidate)
            consolidate(root)
    elif args.mode=='run':
        run_stages(root,read(root/'queue.json'));consolidate(root)


if __name__=='__main__':main()
