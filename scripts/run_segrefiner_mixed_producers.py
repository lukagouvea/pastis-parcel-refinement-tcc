#!/usr/bin/env python3
"""Single-split SegRefiner synthetic warm start, dual-producer80/20 BCE+Edge."""
import argparse
from pathlib import Path
import shutil
import sys
import time
import math
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
from parcel_hrnet.engine import digest,save_json
from parcel_mixed import producer_training as e
from parcel_mixed import producer_campaign as audit
from parcel_mixed.producers import producer_for


def prepare(root,request):
    if (root/'source_provenance.json').exists():
        if audit.read(root/'config.json')['request']!=request:raise ValueError('Request changed')
        audit.verify_campaign(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('New experiment directory required')
    error_weight=request.get('original_error_weight',1.)
    lr=request.get('learning_rate',1e-6)
    if error_weight not in (1.,3.) or lr not in (1e-6,3e-6):raise ValueError('Predeclared original-error/LR experiment required')
    reference=Path(request['cascade_reference']);audit.verify_campaign(reference)
    from parcel_segrefiner.agnostic import verify_case
    source=Path(request['synthetic_source']);warm=verify_case(source,'long_60');run=source/'trials/long_60'
    source_config=audit.read(run/'config.json');splits=audit.read(source/'split_manifest.json')
    if (warm['completed_epoch']!=60 or warm['best_epoch']!=18 or source_config['image_channels']!=10
            or source_config['synthetic_repeats']!=4 or source_config['synthetic_generator']!='model_agnostic_v2'):
        raise ValueError('Original ten-band v2 synthetic checkpoint required')
    reference_splits=audit.read(reference/'split_manifest.json')
    if splits!=reference_splits:raise ValueError('Synthetic warm-start split differs from mixed split')
    prior=audit.read(Path(request['segrefiner_mixed_reference'])/'config.json')['models']['segrefiner']
    c=prior.copy();c.pop('epoch_logging',None)
    roots=audit.read(reference/'config.json')['producers']
    c.update(model='segrefiner',name='segrefiner_hrnet_unet_oof80_strong20_bce_edge',loss='bce_edge',split_id=1,
        initialization='synthetic',warm_start=str(run/'best_model.pth'),producers=roots,coarse_run=roots['unet2d'],
        epochs=30,patience=6,min_delta=1e-4,initial_stage='decoder',unfreeze_on_plateau=False,
        learning_rate=lr,original_error_weight=error_weight,encoder_learning_rate=1e-7,weight_decay=0.,batch_size=3,accumulation_steps=1,
        training_source='mixed_producer_oof',validation_source='both_real_oof',selection_source='mean_geometry_both_producers_fold4',
        seed=42,grad_clip=1.,amp=True,real_only=False,presentations_per_patch=5,
        mixed_coarse_ratio=dict(real=.8,synthetic_strong=.2),conditional_real_producer_probability=dict(hrnet=.5,unet2d=.5))
    if digest(c['warm_start'])!=warm['best_checkpoint_sha256']:raise ValueError('Synthetic checkpoint mismatch')
    root.mkdir(parents=True,exist_ok=True)
    settings=dict(request=request,training=c,producers=roots,existing_oof_authorized=True,
        indirect_test_fold_dependency=True,independent_outer_test=False,selection_metric='mean_geometry_both_producers',
        mixture_ratio=dict(real=.8,synthetic_strong=.2))
    save_json(root/'config.json',settings)
    for name in ['split_manifest.json','input_provenance.json','test_input_provenance.json','oof_provenance.json']:
        shutil.copy2(reference/name,root/name)
    for name in ['parcel_mixed','parcel_cascade','parcel_segrefiner','parcel_hrnet','parcel_unet2d','scripts','tests','configs']:
        shutil.copytree(ROOT/name,root/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    script=root/'code/scripts/run_segrefiner_mixed_producers.py'
    queue=[dict(name=m,command=[sys.executable,'-u',str(script),m,'--root',str(root)]) for m in ['preflight','train','test_hrnet','test_unet2d','report']]
    save_json(root/'queue.json',queue)
    files={str(p.relative_to(root)):digest(p) for p in (root/'code').rglob('*') if p.is_file()}
    files.update({name:digest(root/name) for name in ['config.json','split_manifest.json','input_provenance.json','test_input_provenance.json','oof_provenance.json','queue.json']})
    save_json(root/'source_provenance.json',dict(files=files,initial_sha256=digest(c['initial_checkpoint']),warm_sha256=digest(c['warm_start']),
        initialization=dict(initialization='synthetic',synthetic_pretraining_used=True,synthetic_epoch=18),
        synthetic_source_completion_sha256=digest(run/'completion.json'),reference_inputs_sha256=digest(reference/'source_provenance.json')))
    audit.verify_campaign(root)
    save_json(root/'prepared.json',dict(model='segrefiner',image_channels=10,pretraining_reused=True,synthetic_epochs_completed=60,synthetic_selected_epoch=18,
        counts={k:len(v) for k,v in splits.items()},samples_per_epoch=7275,source_counts_per_epoch=dict(real=5820,synthetic_strong=1455),
        conditional_real_producer_probability=dict(hrnet=.5,unet2d=.5),loss='bce_edge',original_error_weight=error_weight,learning_rate=lr,epochs=30,patience=6,test_fold=5,cross_validation=False))
    print('PREPARED',audit.read(root/'prepared.json'),flush=True)


def validate_preflight(root,proof=None):
    p=audit.read(root/'gpu_preflight.json') if proof is None else proof
    expected_weight=audit.read(root/'config.json')['training'].get('original_error_weight',1.)
    if (p.get('valid') is not True or p.get('model')!='segrefiner' or p.get('loss')!='bce_edge'
            or p['source_sha256']!=digest(root/'source_provenance.json') or p.get('warm_start_verified') is not True
            or set(p['sources'])!={'hrnet_oof','unet2d_oof','synthetic_strong'} or not p['frozen_input_filters_unchanged']
            or not math.isfinite(p['head_update_l1']) or p['head_update_l1']<=0
            or len(p['extra_band_updates'])!=7 or any(not math.isfinite(v) or v<=0 for v in p['extra_band_updates'])
            or p.get('original_error_weight',1.)!=expected_weight
            or (expected_weight>1 and p['optimization'].get('original_error_fraction',0)<=0)
            or p['optimization']['edge']<=0):raise ValueError('Finite BCE+Edge decoder/spectral updates and all three sources required')


def preflight(root):
    import torch
    from torch.utils.data import DataLoader,Subset
    if (root/'gpu_preflight.json').exists():validate_preflight(root);return
    settings=audit.verify_campaign(root);c=settings['training'];model,loss,opt,_,scaler=e.components(c,'segrefiner')
    data=e.mixed_dataset(settings,audit.read(root/'split_manifest.json')['train']);data.set_epoch(1)
    slots={p:next(5*i+s for i,r in enumerate(data.rows) for s in range(4) if producer_for(c['seed'],1,int(r['patch_id']),s)==p) for p in ['hrnet','unet2d']}
    loader=DataLoader(Subset(data,[slots['hrnet'],slots['unet2d'],4]),batch_size=3,num_workers=0,
        generator=torch.Generator().manual_seed(c['seed']))
    layer=model.denoise_model.input_blocks[0][0]
    head=[p for n,p in model.denoise_model.named_parameters() if n.startswith('out.') and n.endswith('weight')][-1]
    old_head=head.detach().clone();old_extra=layer.extra_weight.detach().clone();old_rgb=layer.rgb_mask_weight.detach().clone()
    started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    from parcel_segrefiner.training import train_epoch
    from parcel_segrefiner.epoch_logging import NullBatchWriter
    optimization,_=train_epoch(model,loader,opt,scaler,loss,c,1,NullBatchWriter(),0)
    torch.cuda.synchronize();seconds=time.monotonic()-started
    validation={}
    for p in ['hrnet','unet2d']:
        val=e.real_dataset(root,'val',p);val.rows=val.rows[:1];val.patch_ids=val.patch_ids[:1]
        validation[p]=e.evaluate_backend(model,val,c,expected_fold=4)
    proof=dict(valid=True,model='segrefiner',loss='bce_edge',original_error_weight=getattr(loss,'error_weight',1.),source_sha256=digest(root/'source_provenance.json'),warm_start_verified=True,
        sources=[r['source'] for r in data.consumed.values()],head_update_l1=float((head-old_head).abs().sum()),
        extra_band_updates=(layer.extra_weight-old_extra).abs().sum((0,2,3)).detach().cpu().tolist(),
        frozen_input_filters_unchanged=bool(torch.equal(layer.rgb_mask_weight,old_rgb)),optimization=optimization,batch_seconds=seconds,
        validation=validation,peak_memory_gib=torch.cuda.max_memory_allocated()/2**30)
    validate_preflight(root,proof);save_json(root/'gpu_preflight.json',proof);print('PREFLIGHT',proof,flush=True)


def report(root):
    training=e.verify_training(root);tests={p:e.verify_test(root,p) for p in ['hrnet','unet2d']}
    config=audit.read(root/'config.json')['training']
    save_json(root/'summary.json',dict(status='completed',model='segrefiner',training=training,tests=tests,cross_validation=False,independent_outer_test=False))
    lines=['# SegRefiner: pré-treino sintético + BCE+Edge80/20','',
        f'Dez bandas; treino nos folds 1–3, validação no 4 e teste no 5. Pré-treino sintético de 60 épocas, checkpoint 18 reutilizado. Ajuste de {training["completed_epoch"]} épocas, melhor época {training["best_epoch"]}.',
        f'Peso da BCE nos erros originais: {config.get("original_error_weight",1.):g}; peso nos acertos: 1. Edge inalterada. LR inicial: {config["learning_rate"]:g}. Coarses HRNet/U-Net2D em 50/50 dentro dos 80% reais; 20% sintéticas fortes.','',
        '| Segmentador | Métrica (%) | Antes | Depois | Δ (p.p.) |','|---|---|---:|---:|---:|']
    for p,r in tests.items():
        for key in ['iou','boundary_iou','precision','recall','ap','ar']:
            a,b=[100*r['metrics'][side][key] for side in ['coarse','refined']]
            lines.append(f'| {p} | {key} | {a:.3f} | {b:.3f} | {b-a:+.3f} |')
    lines+=['','AP50primária comconfiançaprópria; auxiliar comconfiançadosegmentador registradaemsummary.json. OOFexistentereutilizado:permanecemdependênciasindiretasdotesteexterno.']
    (root/'README.md').write_text('\n'.join(lines)+'\n');audit.seal_outputs(root,root,extras=['summary.json','README.md'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','verify','run','preflight','train','test_hrnet','test_unet2d','report'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--config',type=Path);args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':prepare(root,audit.read(args.config));return
    audit.verify_campaign(root)
    if args.mode=='verify':return
    from scripts.run_hrnet import exclusive_lock
    if args.mode=='run':
        from scripts.run_temporal_median_experiment import run_stages
        with exclusive_lock(root/'controller.lock'):run_stages(root,audit.read(root/'queue.json'))
        return
    with exclusive_lock(root/'gpu_execution.lock'):
        if args.mode=='preflight':preflight(root);return
        validate_preflight(root)
        if args.mode=='train':e.train(root)
        elif args.mode.startswith('test_'):e.test(root,args.mode[5:])
        elif args.mode=='report':report(root)


if __name__=='__main__':main()
