"""Paired synthetic training trials across channels, optimizer and learning rate."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset
from torch.utils.tensorboard import SummaryWriter

from parcel_hrnet.engine import digest, save_json, save_checkpoint
from .curriculum import SyntheticCoarseDataset
from .data import SegRefinerDataset
from .legacy_optimization import build_optimizer, configure_stage, DenoisingLoss
from .legacy_state import capture_rng, restore_rng
from .model import SegRefinerLR
from .pilot import probe
from .scoring import compare_patch, summarize_comparison
from .spectral import spectral_audit
from .training import train_epoch, validate_config


def search_candidates(settings):
    channels = settings['image_channels']
    rates = settings['learning_rates']
    if (not channels or len(set(channels)) != len(channels)
            or any(type(c) is not int or c not in (3,10) for c in channels)):
        raise ValueError('Distinct RGB/ten-band channel choices required')
    if not rates or set(rates)-{'adamw','sgd'}:
        raise ValueError('Choose AdamW and/or SGD')
    for key, upper in [('epochs_per_candidate',5),('validation_subset_size',482)]:
        value = settings[key]
        if type(value) is not int or not 1 <= value <= upper:
            raise ValueError(f'Invalid {key}')
    candidates = []
    for optimizer, values in rates.items():
        if (not values or len(set(values)) != len(values)
                or any(not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0 for value in values)):
            raise ValueError('Distinct finite positive learning rates required')
        for lr in values:
            for channel in channels:
                rate = f'{lr:.8g}'.replace('.','p').replace('-','m').replace('+','p')
                candidates.append(dict(name=f'{"rgb" if channel==3 else "ten_bands"}_{optimizer}_{rate}',
                                       image_channels=channel,optimizer=optimizer,learning_rate=float(lr)))
    if len({c['name'] for c in candidates}) != len(candidates):
        raise ValueError('Candidate names collide')
    return candidates


def selection_score(metrics):
    value = metrics.get('confidence_diagnostics',{}).get('refined_mask_coarse_score_ap50')
    if value is None or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Validation AP50 with HRNet object scores is required')
    return float(value)


def validate_preflight_certificate(proof, source_signature, initial_sha256, candidates):
    if (proof.get('status')!='passed' or proof.get('source_provenance_sha256')!=source_signature
            or proof.get('initial_checkpoint_sha256')!=initial_sha256 or proof.get('candidates')!=candidates
            or proof.get('rgb_ten_band_equivalent') is not True):
        raise ValueError('GPU preflight sources, candidates or initial weights do not match')
    if set(proof.get('variants',{}))!={candidate['name'] for candidate in candidates}:
        raise ValueError('GPU preflight must cover every candidate')
    for candidate in candidates:
        result=proof['variants'][candidate['name']]
        update=result.get('parameter_update_l1',0.)
        if result.get('finite') is not True or not math.isfinite(update) or update<=0:
            raise ValueError('GPU preflight must verify finite updates')
        if candidate['image_channels']==10:
            updates=result.get('extra_band_updates',[])
            if (len(updates)!=7 or any(not math.isfinite(value) or value<=0 for value in updates)
                    or result.get('original_buffers_unchanged') is not True):
                raise ValueError('GPU preflight must verify all new bands and preserve RGB/mask buffers')


def trial_config(settings, candidate):
    base = settings['base_config']
    if base['splits'] != dict(train=[1,2,3],val=[4],test=[5]):
        raise ValueError('Fixed geographic split required')
    c = {**base,**candidate,'epochs':settings['epochs_per_candidate'],'training_source':'synthetic',
         'encoder_learning_rate':candidate['learning_rate']*.1,'texture_weight':0.,
         'unfreeze_on_plateau':False,'initial_stage':'decoder','weight_decay':0.}
    validate_config(c)
    return c


def full_trial_config(settings, candidate):
    c=trial_config(settings,candidate)
    if candidate not in settings.get('selected_candidates', [candidate]):raise ValueError('Validation-selected candidate required')
    epochs=settings['full_epochs'];patience=settings['full_patience'];repeats=settings['full_synthetic_repeats']
    if type(epochs) is not int or epochs<1 or type(patience) is not int or patience<1 or repeats!=4:
        raise ValueError('Positive full epochs/patience and four synthetic masks required')
    c.update(epochs=epochs,patience=patience,synthetic_repeats=repeats,amp_initial_scale=1024.)
    validate_config(c)
    return c


def make_dataset(rows, c, augment=False, synthetic=False, validation=False):
    dataset = SegRefinerDataset(c['coarse_run'],rows,augment,c['model_size'],c['pad_width'],
                               temporal_mode=c.get('temporal_mode','first'),image_channels=c['image_channels'],
                               coarse_root=c.get('validation_coarse_run') if validation else None,load_coarse=not synthetic)
    if synthetic:
        return SyntheticCoarseDataset(dataset,c['synthetic_repeats'],c['seed'],c['synthetic_identity_probability'])
    return dataset


def make_preflight_loader(rows, c):
    if len(rows)!=c['batch_size']:raise ValueError('One distinct training patch per batch element required')
    train=make_dataset(rows,c,True,True);train.set_epoch(1)
    indices=[index*train.repeats for index in range(len(rows))]
    return DataLoader(Subset(train,indices),batch_size=c['batch_size'],num_workers=0,
                      generator=torch.Generator().manual_seed(c['seed']))


def validate_splits(splits):
    if set(splits) != {'train','val_subset','val_full'} or not all(splits.values()):
        raise ValueError('Training and complete/proxy validation splits required')
    if any(row['fold'] not in (1,2,3) for row in splits['train']):
        raise ValueError('Only folds 1–3 may train')
    for key in ('val_subset','val_full'):
        if any(row['fold'] != 4 for row in splits[key]):
            raise ValueError('Only fold 4 may validate')
    ids = {key:{row['patch_id'] for row in rows} for key,rows in splits.items()}
    if any(len(ids[key])!=len(splits[key]) for key in splits) or ids['train']&ids['val_full'] or not ids['val_subset']<=ids['val_full']:
        raise ValueError('Invalid, overlapping or duplicate patches')


def score_full_validation(run, dataset, c, output_name='validation_full'):
    rows = []
    for index in range(len(dataset)):
        sample = dataset.native(index);pid=sample['metadata']['patch_id']
        mask=np.load(run/output_name/f'masks/{pid}.npy',allow_pickle=False)
        probability=np.load(run/output_name/f'probabilities/{pid}.npy',allow_pickle=False)
        row=compare_patch(sample['coarse_mask'].numpy(),mask,sample['encoded_target'],
                          sample['coarse_probability'],probability,[0.,1.])
        row['patch_id']=pid;rows.append(row)
    save_json(run/output_name/'score_per_patch.json',rows)
    return summarize_comparison(rows,[0.,1.],bootstrap_repetitions=2000,seed=c['seed'])


def verify_trial_outputs(run, summary):
    seal_path=run/'completion.json'
    if not seal_path.exists():raise ValueError('Candidate completion record missing')
    seal=json.loads(seal_path.read_text())
    if digest(run/'summary.json')!=seal['summary_sha256'] or digest(run/'config.json')!=seal['config_sha256']:
        raise ValueError('Candidate summary or configuration changed')
    full=run.parent.name=='full';campaign=run.parent.parent if full else run.parent
    settings=json.loads((campaign/'search_config.json').read_text())
    matches=[c for c in search_candidates(settings) if c['name']==run.name]
    if (len(matches)!=1 or summary['candidate']!=matches[0] or summary.get('full_training',False) is not full
            or json.loads((run/'config.json').read_text())!=(full_trial_config(settings,matches[0]) if full else trial_config(settings,matches[0]))):
        raise ValueError('Completed output belongs to a different candidate')
    if full and matches[0] not in json.loads((campaign/'selection.json').read_text())['winners']:
        raise ValueError('Full model no longer selected')
    if full and settings.get('validation_hrnet_reference'):
        from parcel_cascade.strict_coarse import verify_validation_cache
        verify_validation_cache(campaign)
        if summary.get('validation_source_sha256')!=digest(campaign/'validation_coarse_provenance.json'):
            raise ValueError('Full validation coarses changed')
    if digest(run/'best_model.pth')!=summary['checkpoint_sha256']:
        raise ValueError('Selected candidate checkpoint changed')
    path=run/'validation_full/provenance_audit.json'
    if not path.exists() or digest(path)!=summary.get('output_audit_sha256'):
        raise ValueError('Validation output audit changed or missing')
    proof=json.loads(path.read_text())
    if (proof.get('valid') is not True or proof['checkpoint_sha256']!=summary['checkpoint_sha256']
            or proof['source_provenance_sha256']!=digest(campaign/'source_provenance.json')):
        raise ValueError('Validation output provenance mismatch')
    for relative,expected in proof['files'].items():
        if digest(run/relative)!=expected:raise ValueError(f'Validation output changed: {relative}')
    metrics=json.loads((run/'validation_full/metrics.json').read_text())
    if summary['validation']!=metrics or not np.isclose(summary['full_ap50_hrnet'],selection_score(metrics),rtol=0,atol=1e-12):
        raise ValueError('Ranking metric does not match audited validation')


def run_trial(root, candidate_name, full=False):
    settings=json.loads((root/'search_config.json').read_text())
    matches=[c for c in search_candidates(settings) if c['name']==candidate_name]
    if len(matches)!=1:raise ValueError('Unprepared candidate')
    candidate=matches[0];c=full_trial_config(settings,candidate) if full else trial_config(settings,candidate)
    if full and candidate not in json.loads((root/'selection.json').read_text())['winners']:
        raise ValueError('Full training requires a validation-selected candidate')
    splits=json.loads((root/'split_manifest.json').read_text())
    validate_splits({k:splits[k] for k in ('train','val_subset','val_full')} if full else splits)
    if full:
        from scripts.run_cascade_synthetic_full import validate_full_splits
        validate_full_splits(splits)
    validation_signature=None
    if full and settings.get('validation_hrnet_reference'):
        from parcel_cascade.strict_coarse import verify_validation_cache
        verify_validation_cache(root);validation_signature=digest(root/'validation_coarse_provenance.json')
    run=root/'full'/candidate_name if full else root/candidate_name;run.mkdir(parents=True,exist_ok=True)
    if (run/'config.json').exists() and json.loads((run/'config.json').read_text())!=c:
        raise ValueError('Candidate configuration changed')
    save_json(run/'config.json',c)
    if (run/'summary.json').exists() and (run/'completion.json').exists():
        summary=json.loads((run/'summary.json').read_text())
        verify_trial_outputs(run,summary)
        return summary
    torch.set_num_threads(c['cpu_threads']);device=torch.device(c['device'])
    random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=SegRefinerLR(c['initial_checkpoint'],device,c['model_size'],c['pad_width'],image_channels=c['image_channels'])
    configure_stage(model,'decoder')
    optimizer=build_optimizer(model,c['learning_rate'],c['encoder_learning_rate'],c['weight_decay'],optimizer=c['optimizer'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=2,min_lr=1e-7)
    scaler=torch.amp.GradScaler('cuda',enabled=c['amp'] and device.type=='cuda',init_scale=c.get('amp_initial_scale',65536.))
    loss_fn=DenoisingLoss(0.).to(device)
    generator=torch.Generator().manual_seed(c['seed'])
    latest=run/'last_checkpoint.pt';first=1;best_epoch=0;best_score=-float('inf');best_state=None;history=[];global_step=0;wait=0
    if latest.exists():
        saved=torch.load(latest,map_location='cpu',weights_only=False)
        if saved['candidate']!=candidate:raise ValueError('Checkpoint belongs to a different candidate')
        if bool(saved.get('full_training'))!=full or saved.get('validation_source_sha256')!=validation_signature:
            raise ValueError('Checkpoint scope or validation source changed')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler']);restore_rng(saved['rng'],generator)
        first=saved['epoch']+1;best_epoch=saved['best_epoch'];best_score=saved['best_score'];best_state=saved['best_state']
        history=saved['history'];global_step=saved['global_step'];wait=saved.get('wait',0);del saved
        save_checkpoint(run/'best_model.pth',best_state)
    train_data=make_dataset(splits['train'],c,True,True)
    subset=make_dataset(splits['val_full'] if full else splits['val_subset'],c,validation=full)
    full_data=make_dataset(splits['val_full'],c,validation=full)
    loader=DataLoader(train_data,batch_size=c['batch_size'],sampler=RandomSampler(train_data,generator=generator),num_workers=0,
                      pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(c['seed']))
    tb=root/'tensorboard'/'full'/candidate_name if full else root/'tensorboard'/candidate_name
    writer=SummaryWriter(str(tb/('val_full' if full else 'val_subset')),purge_step=first if latest.exists() else None)
    batch_writer=SummaryWriter(str(tb/'train_batches'),purge_step=global_step+1 if latest.exists() else None)
    def snapshot(epoch):
        save_checkpoint(latest,dict(epoch=epoch,candidate=candidate,model=model.state_dict(),optimizer=optimizer.state_dict(),
           scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),rng=capture_rng(generator),best_epoch=best_epoch,
           best_score=best_score,best_state=best_state,history=history,global_step=global_step,wait=wait,
           full_training=full,validation_source_sha256=validation_signature))
        save_json(run/'history.json',history)
    def assessment(epoch):
        return probe(model,subset,c,loss_fn,writer,epoch,run/('validation_epochs' if full else 'validation_subset')/f'epoch_{epoch:02d}')
    start=time.monotonic()
    try:
        if not latest.exists():
            metrics=assessment(0);best_score=selection_score(metrics);scheduler.step(best_score)
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            save_checkpoint(run/'best_model.pth',best_state)
            history.append(dict(epoch=0,event='pretrained_baseline',validation=metrics,validation_score=best_score,best_epoch=0))
            snapshot(0)
        for epoch in range(first,c['epochs']+1):
            if full and wait>=c['patience']:break
            train_data.set_epoch(epoch)
            print(f'SYNTHETIC {candidate_name} epoch={epoch}/{c["epochs"]} samples={len(train_data)}',flush=True)
            epoch_start=time.monotonic()
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
            layer=model.denoise_model.input_blocks[0][0]
            before=layer.extra_weight.detach().clone() if spectral_audit(model) else None
            optimization,global_step=train_epoch(model,loader,optimizer,scaler,loss_fn,c,epoch,batch_writer,global_step)
            audit=spectral_audit(model)
            if audit:
                delta=(layer.extra_weight.detach()-before).abs().sum((0,2,3)).cpu().tolist()
                if not audit['extra_weight_trainable'] or not all(math.isfinite(x) and x>0 for x in delta):
                    raise RuntimeError('All seven extra bands must update each epoch')
                audit['updates_by_band']=delta;save_json(run/'spectral_audit.json',dict(epoch=epoch,**audit))
            metrics=assessment(epoch);score=selection_score(metrics);scheduler.step(score)
            improved=score>best_score+c['min_delta']
            wait=0 if improved else wait+1
            if improved:
                best_score=score;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if device.type=='cuda':
                optimization['peak_memory_gib']=torch.cuda.max_memory_allocated()/2**30
                batch_writer.add_scalar('gpu/peak_memory_gib',optimization['peak_memory_gib'],global_step)
            writer.add_scalar('selection/ap50_hrnet_scores',score,epoch)
            for group in optimizer.param_groups:batch_writer.add_scalar('optimizer/lr_'+group['name'],group['lr'],global_step)
            history.append(dict(epoch=epoch,optimization=optimization,validation=metrics,validation_score=score,
                                best_epoch=best_epoch,best_score=best_score,spectral_audit=audit,seconds=time.monotonic()-epoch_start))
            snapshot(epoch)
            if improved:save_checkpoint(run/'best_model.pth',best_state)
            save_json(run/'progress.json',dict(epoch=epoch,best_epoch=best_epoch,best_score=best_score,wait=wait,phase='training',updated_at=time.time()))
            print(f'epoch={epoch} proxy_AP50_HRNet={score:.6f} best_epoch={best_epoch} best={best_score:.6f}',flush=True)
        model.load_state_dict(best_state)
        save_json(run/'progress.json',dict(epoch=history[-1]['epoch'],best_epoch=best_epoch,phase='full_validation',updated_at=time.time()))
        with SummaryWriter(str(tb/'val_full')) as full_writer:
            validation=probe(model,full_data,c,loss_fn,full_writer,best_epoch,run/'validation_full')
            full_writer.add_scalar('selection/ap50_hrnet_scores',selection_score(validation),best_epoch)
        scores=score_full_validation(run,full_data,c)
        if not np.isclose(scores['variants']['1']['all']['ap50'],selection_score(validation),rtol=0,atol=1e-12):
            raise ValueError('Full HRNet score metric mismatch')
        save_json(run/'validation_full/metrics.json',validation)
        expected={row['patch_id'] for row in splits['val_full']}
        output_files={}
        for folder in ('masks','probabilities'):
            actual={int(path.stem) for path in (run/'validation_full'/folder).glob('*.npy')}
            if actual!=expected:raise ValueError('Full validation output coverage mismatch')
            for pid in sorted(expected):
                relative=f'validation_full/{folder}/{pid}.npy';output_files[relative]=digest(run/relative)
        for relative in ('validation_full/metrics.json','validation_full/score_per_patch.json'):
            output_files[relative]=digest(run/relative)
        checkpoint_sha=digest(run/'best_model.pth')
        save_json(run/'validation_full/provenance_audit.json',dict(valid=True,patches=len(expected),geographic_fold=4,
                  checkpoint_sha256=checkpoint_sha,source_provenance_sha256=digest(root/'source_provenance.json'),files=output_files))
        summary=dict(candidate=candidate,epochs=c['epochs'],best_epoch=best_epoch,best_proxy_ap50_hrnet=best_score,
                     train_patches=len(splits['train']),training_samples_per_epoch=len(train_data),validation_subset_patches=len(subset),
                     validation_full_patches=len(full_data),validation=validation,score_comparison=scores,
                     full_ap50_hrnet=scores['variants']['1']['all']['ap50'],checkpoint_sha256=checkpoint_sha,
                     output_audit_sha256=digest(run/'validation_full/provenance_audit.json'),
                     source_provenance_sha256=digest(root/'source_provenance.json'),test_evaluated=False,
                     optimizer=c['optimizer'],initial_checkpoint_sha256=digest(c['initial_checkpoint']),seconds_this_execution=time.monotonic()-start,
                     full_training=full,completed_epoch=history[-1]['epoch'],validation_source_sha256=validation_signature)
        save_json(run/'summary.json',summary)
        save_json(run/'completion.json',dict(summary_sha256=digest(run/'summary.json'),config_sha256=digest(run/'config.json')))
        save_json(run/'progress.json',dict(epoch=history[-1]['epoch'],best_epoch=best_epoch,best_score=best_score,phase='trained',updated_at=time.time()))
        return summary
    finally:
        writer.close();batch_writer.close()
