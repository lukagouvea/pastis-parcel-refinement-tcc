"""Short, paired loss ablations using training and validation only."""
from __future__ import annotations
import csv
import json
import math
from pathlib import Path
import random
import re
import time
import numpy as np
import torch
from torch.utils.data import DataLoader,RandomSampler
from torch.utils.tensorboard import SummaryWriter

from parcel_hrnet.engine import save_json,save_array,save_checkpoint,digest
from parcel_hrnet.metrics import object_ap_ar
from .data import SegRefinerDataset,crop_triplet
from .model import SegRefinerLR
from .metrics import PairedMetrics
from .training import train_epoch,log_metrics,panel,validate_config
from .legacy_optimization import DenoisingLoss,q_sample,configure_stage,build_optimizer,PlateauController
from .legacy_state import capture_rng,restore_rng
from .losses import OverlapDenoisingLoss
from .delineation_losses import ParcelDelineationLoss
from .spectral import spectral_audit


def pilot_candidates(settings):
    """Normalize legacy texture weights or explicit, uniquely named losses."""
    if ('texture_weights' in settings)==('loss_candidates' in settings):
        raise ValueError('Specify texture_weights or loss_candidates, exclusively')
    if 'texture_weights' in settings:
        candidates=[dict(name=f'texture_{w:g}',texture_weight=w,tanimoto_weight=0.) for w in settings['texture_weights']]
    else:
        candidates=settings['loss_candidates']
    if not candidates:raise ValueError('At least one loss candidate required')
    names=set()
    extra_weights={'bce_weight','dice_weight','boundary_weight','boundary_dice_weight','edge_weight'}
    for candidate in candidates:
        required={'name','texture_weight','tanimoto_weight'}
        if not required<=set(candidate) or set(candidate)-required-extra_weights-{'image_channels'}:raise ValueError('Invalid loss candidate fields')
        if 'image_channels' in candidate and (type(candidate['image_channels']) is not int or candidate['image_channels'] not in (3,10)):
            raise ValueError('Only RGB or ten bands supported')
        name=candidate['name']
        if not isinstance(name,str) or not re.fullmatch(r'[a-z][a-z0-9_]*',name) or name in names:
            raise ValueError('Distinct safe candidate names required')
        names.add(name)
        for key in set(candidate)-{'name','image_channels'}:
            value=candidate[key]
            if not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:raise ValueError('Finite nonnegative loss weights required')
        if extra_weights&set(candidate):
            if candidate['texture_weight'] or candidate['tanimoto_weight']:raise ValueError('Separate contour/Dice ablation from texture and Tanimoto')
            if not any(candidate.get(key,1. if key=='bce_weight' else 0.) for key in extra_weights):raise ValueError('All loss weights are zero')
    return candidates


def select_validation_subset(rows,size,seed):
    if size<1 or not rows:raise ValueError('Nonempty validation and positive size required')
    if any(r['fold']!=4 for r in rows):raise ValueError('Pilot validation is restricted to geographic fold 4')
    rows=sorted(rows,key=lambda r:r['patch_id'])
    if len({r['patch_id'] for r in rows})!=len(rows):raise ValueError('Duplicate validation patch')
    size=min(size,len(rows))
    def stratum(row):
        area=row['coarse_area']
        if area<0:raise ValueError('Negative coarse area')
        return 0 if area==0 else 1 if area<512 else 2 if area<=1024 else 3 if area<=4096 else 4
    groups={}
    for row in rows:groups.setdefault(stratum(row),[]).append(row)
    keys=sorted(groups)
    quotas={k:0 for k in keys}
    # Retain rare empty/tiny masks when the budget permits, then allocate
    # proportionally to coarse-area strata. Full validation confirms the proxy.
    for k in sorted(keys,key=lambda k:(-len(groups[k]),k))[:min(size,len(keys))]:quotas[k]=1
    while sum(quotas.values())<size:
        eligible=[k for k in keys if quotas[k]<len(groups[k])]
        k=max(eligible,key=lambda k:(size*len(groups[k])/len(rows)-quotas[k],-k))
        quotas[k]+=1
    rng=np.random.default_rng(seed)
    chosen=[]
    for k in keys:
        order=rng.permutation(len(groups[k]))[:quotas[k]]
        chosen.extend(groups[k][i] for i in order)
    return sorted(chosen,key=lambda r:r['patch_id'])


def pilot_split(manifest,validation_size,seed):
    train=manifest['rows']['train'];val=manifest['rows']['val']
    if any(r['fold'] not in (1,2,3) for r in train):raise ValueError('Train must use folds 1–3')
    if {r['patch_id'] for r in train}&{r['patch_id'] for r in val}:raise ValueError('Train/validation overlap')
    return dict(train=train,val_subset=select_validation_subset(val,validation_size,seed),val_full=val)


def confidence_diagnostics(coarse,refined,target,coarse_probability,refined_probability):
    target=np.asarray(target);valid=target!=19
    masks={'coarse':(np.asarray(coarse)==1)&valid,'refined':(np.asarray(refined)==1)&valid}
    truth=(target==1)&valid
    result=dict(changed_valid_pixels=int(((masks['coarse']!=masks['refined'])&valid).sum()),valid_pixels=int(valid.sum()))
    for mask_name,mask in masks.items():
        for score_name,probability in [('coarse',coarse_probability),('refined',refined_probability)]:
            probability=np.asarray(probability)
            if probability.shape!=target.shape or not np.isfinite(probability).all():raise ValueError('Invalid probability map')
            ap,_,_,_=object_ap_ar(mask,truth,probability)
            result[f'{mask_name}_mask_{score_name}_score_ap50']=ap if valid.any() else None
    return result


@torch.inference_mode()
def probe(model,dataset,c,loss_fn,writer=None,epoch=0,output=None,expected_fold=4):
    model.eval();meter=PairedMetrics(c['boundary_tolerance_pixels'])
    sums=dict(loss=0.,bce=0.,texture=0.);loss_count=0;empty=0;tiny=0;records=[]
    sums={key:0. for key in getattr(loss_fn,'component_names',sums)}
    diagnostic_sums={};diagnostic_patches=0;changed=0;valid_pixels=0
    device=next(model.parameters()).device;start=time.monotonic()
    visuals=set(np.random.default_rng(c['seed']).permutation(dataset.patch_ids)[:c['tensorboard_images']].tolist())
    for i in range(len(dataset)):
        sample=dataset.native(i);pid=sample['metadata']['patch_id']
        if expected_fold not in (1,2,3,4,5) or sample['metadata']['geographic_fold']!=expected_fold:
            raise ValueError('Inference requires the explicitly selected evaluation fold')
        coarse=sample['coarse_mask'].numpy();target=sample['encoded_target']
        refined,probability=model.refine(sample['image'],coarse,seed=(c['seed']+pid)%(2**63))
        empty+=int(not coarse.any());tiny+=int(0<int(coarse.sum())<512)
        meter.update(coarse,refined,target,sample['coarse_probability'],probability)
        cropped=crop_triplet(sample,dataset.model_size,dataset.pad_width,False)
        batch={k:v[None].to(device) for k,v in cropped.items() if isinstance(v,torch.Tensor)}
        if batch['valid_mask'].any():
            generator=torch.Generator(device=device).manual_seed((c['seed']+pid)%(2**63))
            t=torch.tensor([pid%6],device=device)
            noisy=q_sample(batch['target'],batch['coarse_mask'],batch['valid_mask'],t,generator)
            logits=model.denoise_model(torch.cat((batch['image'],noisy),1),t)
            _,components=loss_fn(logits,batch['target'],batch['valid_mask'])
            for key in sums:
                if not np.isfinite(components[key]):raise FloatingPointError('Nonfinite pilot validation loss')
                sums[key]+=components[key]
            loss_count+=1
        if output is not None:
            diagnostics=confidence_diagnostics(coarse,refined,target,sample['coarse_probability'],probability)
            changed+=diagnostics['changed_valid_pixels'];valid_pixels+=diagnostics['valid_pixels']
            if diagnostics['valid_pixels']:
                diagnostic_patches+=1
                for key,value in diagnostics.items():
                    if key.endswith('_ap50'):diagnostic_sums[key]=diagnostic_sums.get(key,0.)+value
            records.append(dict(patch_id=pid,geographic_fold=expected_fold,**diagnostics))
            save_array(output/'masks'/f'{pid}.npy',refined.astype(np.uint8))
            save_array(output/'probabilities'/f'{pid}.npy',probability)
        if writer and pid in visuals:writer.add_image(f'predictions/patch_{pid}',panel(sample,refined,probability),epoch)
        if (i+1)%32==0 or i+1==len(dataset):print(f'validation epoch={epoch} patch={i+1}/{len(dataset)} elapsed={time.monotonic()-start:.1f}s',flush=True)
    if not loss_count:raise ValueError('No valid validation pixels')
    metrics=meter.compute();metrics.update({k:v/loss_count for k,v in sums.items()})
    metrics.update(loss_patches=loss_count,empty_masks_kept=empty,nonempty_below_512_refined=tiny,patches=len(dataset),seconds=time.monotonic()-start)
    if output is not None:
        metrics['confidence_diagnostics']={k:v/max(diagnostic_patches,1) for k,v in diagnostic_sums.items()}
        metrics['confidence_diagnostics'].update(changed_valid_pixels=changed,valid_pixels=valid_pixels,changed_fraction=changed/max(valid_pixels,1))
        output.mkdir(parents=True,exist_ok=True)
        with (output/'per_patch_diagnostics.csv').open('w',newline='') as stream:
            out=csv.DictWriter(stream,fieldnames=list(records[0]));out.writeheader();out.writerows(records)
    if writer:log_metrics(writer,metrics,epoch)
    return metrics


def run_trial(root,weight=None,*,candidate_name=None):
    settings=json.loads((root/'pilot_config.json').read_text())
    candidates=pilot_candidates(settings)
    if candidate_name is None:
        if weight is None:raise ValueError('Candidate required')
        candidate_name=f'texture_{weight:g}'
    matches=[item for item in candidates if item['name']==candidate_name]
    if len(matches)!=1:raise ValueError('Unprepared candidate')
    candidate=matches[0]
    c={**settings['base_config'],**{k:v for k,v in candidate.items() if k!='name'},'epochs':settings['epochs_per_candidate']}
    validate_config(c)
    if c['epochs']>c['min_stage_epochs']:raise ValueError('Short pilot must finish before encoder adaptation')
    run=root/candidate_name;run.mkdir(exist_ok=True)
    if (run/'summary.json').exists():return json.loads((run/'summary.json').read_text())
    save_json(run/'config.json',c)
    splits=json.loads((root/'split_manifest.json').read_text())
    def dataset(name,augment=False):
        return SegRefinerDataset(c['coarse_run'],splits[name],augment,c['model_size'],c['pad_width'],temporal_mode=c['temporal_mode'],image_channels=c.get('image_channels',3))
    device=torch.device(c['device']);torch.set_num_threads(c['cpu_threads'])
    random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=SegRefinerLR(c['initial_checkpoint'],device,c['model_size'],c['pad_width'],image_channels=c.get('image_channels',3))
    controller=PlateauController(c['initial_stage'],c['unfreeze_on_plateau'],c['unfreeze_patience'],c['patience'],c['min_stage_epochs'],c['min_delta'])
    configure_stage(model,controller.stage)
    optimizer=build_optimizer(model,c['learning_rate'],c['encoder_learning_rate'],c['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=2,min_lr=1e-7)
    scaler=torch.amp.GradScaler('cuda',enabled=c['amp'] and device.type=='cuda')
    extra_weights={'bce_weight','dice_weight','boundary_weight','boundary_dice_weight','edge_weight'}
    if extra_weights&set(candidate):
        loss_fn=ParcelDelineationLoss(**{key:candidate[key] for key in extra_weights if key in candidate}).to(device)
    else:
        loss_fn=(OverlapDenoisingLoss(c['texture_weight'],c['tanimoto_weight']) if 'loss_candidates' in settings else DenoisingLoss(c['texture_weight'])).to(device)
    generator=torch.Generator().manual_seed(c['seed'])
    first=1;best_epoch=0;best_state=None;global_step=0;history=[]
    latest=run/'last_checkpoint.pt'
    if latest.exists():
        state=torch.load(latest,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']);controller.__dict__.update(state['controller'])
        configure_stage(model,controller.stage);optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
        restore_rng(state['rng'],generator)
        first=state['epoch']+1;best_epoch=state['best_epoch'];best_state=state['best_state']
        global_step=state['global_step'];history=state['history']
        save_checkpoint(run/'best_model.pth',best_state);del state
    train_data=dataset('train',True);val_subset=dataset('val_subset');val_full=dataset('val_full')
    loader=DataLoader(train_data,batch_size=c['batch_size'],sampler=RandomSampler(train_data,generator=generator),num_workers=0,
                      pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(c['seed']))
    tb=root/'tensorboard'/candidate_name
    writer=SummaryWriter(str(tb/'val_subset'),purge_step=first if latest.exists() else None)
    batch_writer=SummaryWriter(str(tb/'train_batches'),purge_step=global_step+1 if latest.exists() else None)
    def snapshot(epoch):
        save_checkpoint(latest,dict(epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),controller=vars(controller).copy(),best_epoch=best_epoch,best_state=best_state,
            global_step=global_step,history=history,rng=capture_rng(generator)))
        save_json(run/'history.json',history)
    start=time.monotonic()
    try:
        if not latest.exists():
            baseline=probe(model,val_subset,c,loss_fn,writer,0)
            controller.best=.5*(baseline['refined']['iou']+baseline['refined']['boundary_iou']);scheduler.step(controller.best)
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            save_checkpoint(run/'best_model.pth',best_state)
            history.append(dict(epoch=0,val_subset=baseline));snapshot(0)
        for epoch in range(first,c['epochs']+1):
            print(f'CANDIDATE {candidate_name} EPOCH {epoch}/{c["epochs"]}',flush=True)
            epoch_start=time.monotonic()
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
            before=spectral_audit(model)
            weights_before=model.denoise_model.input_blocks[0][0].extra_weight.detach().clone() if before else None
            optimization,global_step=train_epoch(model,loader,optimizer,scaler,loss_fn,c,epoch,batch_writer,global_step)
            audit=spectral_audit(model)
            if audit:
                delta=(model.denoise_model.input_blocks[0][0].extra_weight.detach()-weights_before).abs().sum((0,2,3)).cpu().tolist()
                audit['updates_by_band']=delta
                if not audit['extra_weight_trainable'] or not all(np.isfinite(x) and x>0 for x in delta):
                    raise RuntimeError('Every added spectral band must update each epoch')
                for band,value in enumerate(delta,3):batch_writer.add_scalar(f'spectral/band_{band}_update_l1',value,global_step)
                save_json(run/'spectral_audit.json',dict(epoch=epoch,**audit))
            if device.type=='cuda':
                optimization['peak_memory_gib']=torch.cuda.max_memory_allocated()/2**30
                batch_writer.add_scalar('gpu/peak_memory_gib',optimization['peak_memory_gib'],global_step)
            validation=probe(model,val_subset,c,loss_fn,writer,epoch)
            score=.5*(validation['refined']['iou']+validation['refined']['boundary_iou'])
            improved,action=controller.update(score,epoch);scheduler.step(score)
            if action=='unfreeze':raise RuntimeError('Pilot unexpectedly reached encoder adaptation')
            if improved:
                best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            history.append(dict(epoch=epoch,optimization=optimization,spectral_audit=audit,val_subset=validation,best_epoch=best_epoch,best_score=controller.best,seconds=time.monotonic()-epoch_start))
            snapshot(epoch)
            if improved:save_checkpoint(run/'best_model.pth',best_state)
            for group in optimizer.param_groups:batch_writer.add_scalar('optimizer/lr_'+group['name'],group['lr'],global_step)
            save_json(run/'progress.json',dict(epoch=epoch,best_epoch=best_epoch,phase='training',updated_at=time.time(),epoch_seconds=history[-1]['seconds']))
        model.load_state_dict(best_state)
        save_json(run/'progress.json',dict(epoch=c['epochs'],best_epoch=best_epoch,phase='full_validation',updated_at=time.time()))
        with SummaryWriter(str(tb/'val_full')) as full_writer:
            full=probe(model,val_full,c,loss_fn,full_writer,best_epoch,run/'validation_full')
        save_json(run/'validation_full/metrics.json',full)
        result=dict(candidate_name=candidate_name,image_channels=c.get('image_channels',3),spectral_audit=spectral_audit(model),texture_weight=float(c['texture_weight']),tanimoto_weight=float(c['tanimoto_weight']),epochs=c['epochs'],train_patches=len(train_data),subset_validation_patches=len(val_subset),
                    full_validation_patches=len(val_full),best_epoch=best_epoch,validation=full,checkpoint_sha256=digest(run/'best_model.pth'),
                    source_provenance_sha256=digest(root/'source_provenance.json'),test_evaluated=False,seconds_this_execution=time.monotonic()-start)
        result['loss_candidate']=candidate
        save_json(run/'summary.json',result)
        return result
    finally:writer.close();batch_writer.close()
