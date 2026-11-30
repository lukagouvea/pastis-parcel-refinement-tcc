from __future__ import annotations
import csv
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from PIL import Image,ImageDraw
from torch.utils.data import DataLoader,RandomSampler
from torch.utils.tensorboard import SummaryWriter

from parcel_hrnet.engine import digest,save_json,save_array,save_checkpoint
from parcel_hrnet.data import temporal_settings
from .data import SegRefinerDataset,crop_triplet,rgb_uint8
from .model import SegRefinerLR
from .metrics import PairedMetrics
from .legacy_optimization import DenoisingLoss,q_sample,configure_stage,build_optimizer,PlateauController,accumulation_weight
from .legacy_state import capture_rng,restore_rng


def validate_config(c):
    source=c.get('training_source','oof')
    if source not in ('oof','synthetic'):raise ValueError('Unknown training coarse source')
    if source=='synthetic':
        repeats=c.get('synthetic_repeats',8);identity=c.get('synthetic_identity_probability',.1)
        if type(repeats) is not int or repeats<1:raise ValueError('Positive integer synthetic repeats required')
        if not np.isfinite(identity) or not 0<=identity<=1:raise ValueError('Invalid synthetic identity probability')
    parts=c['splits']
    if set(parts)!=set(('train','val','test')) or any(not parts[k] for k in parts):raise ValueError('Three nonempty fixed splits required')
    folds=[f for key in parts for f in parts[key]]
    if sorted(folds)!=[1,2,3,4,5]:raise ValueError('Geographic folds must be disjoint and cover 1..5')
    if c['area_thr']!=0 or c['empty_coarse']!='keep_empty_and_evaluate':raise ValueError('No tiny-mask bypass; keep empty masks')
    temporal_settings(c)
    if c['positive_class']!=1 or not c['ignore_void'] or not c['margin_to_background']:raise ValueError('Invalid binary protocol')
    for key in ('epochs','batch_size','accumulation_steps','learning_rate','encoder_learning_rate','grad_clip','patience','unfreeze_patience','min_stage_epochs'):
        if c[key]<=0:raise ValueError(f'{key} must be positive')
    if c['num_workers']!=0:raise ValueError('This reproducible trainer uses zero workers for shared augmentation RNG')
    if c['model_size']<64 or c['model_size']%32 or c['pad_width']<0:raise ValueError('Invalid crop')
    if c['initial_stage'] not in ('decoder','late_encoder','full'):raise ValueError('Invalid stage')
    if c['max_samples'] is not None and c['max_samples']<=0:raise ValueError('Invalid smoke sample limit')


def dataset_for(run,c,split,augment=False):
    manifest=json.loads((run/'split_manifest.json').read_text())
    dataset=SegRefinerDataset(c['coarse_run'],manifest['rows'][split],augment,c['model_size'],c['pad_width'],temporal_mode=temporal_settings(c))
    if split=='train' and augment and c.get('training_source')=='synthetic':
        from .curriculum import SyntheticCoarseDataset
        return SyntheticCoarseDataset(dataset,c.get('synthetic_repeats',8),c['seed'],c.get('synthetic_identity_probability',.1))
    return dataset


def panel(sample,refined,probability):
    image=sample['image']
    rgb=rgb_uint8(image[[2,1,0]] if image.shape[0]==10 else image);target=sample['target'].numpy();valid=sample['valid_mask'].numpy()
    coarse=sample['coarse_mask'].numpy()
    h,w=target.shape
    def visual(mask):return np.repeat((mask*255).astype(np.uint8)[...,None],3,2)
    prob=np.stack([probability*255,probability*180,(1-probability)*255],-1).astype(np.uint8)
    errors=np.zeros_like(rgb);errors[refined&~target]=[255,0,0];errors[~refined&target]=[0,80,255]
    parts=[rgb,visual(coarse),visual(refined),visual(target),prob,errors]
    for part in parts[1:]:part[~valid]=128
    image=Image.new('RGB',(w*len(parts),h+24),(24,24,24));draw=ImageDraw.Draw(image)
    rgb_label='RGB median' if sample['metadata'].get('temporal_mode')=='median' else 'RGB t=0'
    for i,(label,part) in enumerate(zip((rgb_label,'Coarse','SegRefiner','GT','P(crop)','Errors FP/FN'),parts)):
        image.paste(Image.fromarray(part),(i*w,24));draw.text((i*w+3,5),label,fill='white')
    return np.asarray(image).transpose(2,0,1).copy()


def log_metrics(writer,metrics,epoch):
    for name in ('coarse','refined'):
        for key in ('iou','gtc','recall','precision','ap','ar','boundary_iou'):
            if metrics[name][key] is not None:writer.add_scalar(f'metrics/{name}/{key}',metrics[name][key],epoch)
        for scale,values in metrics[name]['by_size'].items():
            for key,value in values.items():writer.add_scalar(f'objects/{name}/{scale}/{key}',value,epoch)
    for key,value in metrics['gains'].items():
        if value is not None:writer.add_scalar(f'gain/{key}',value,epoch)
    for key in ('loss','bce','texture'):writer.add_scalar(f'loss/{key}',metrics[key],epoch)
    for key in ('tanimoto','dice','boundary','boundary_dice','edge'):
        if key in metrics:writer.add_scalar(f'loss/{key}',metrics[key],epoch)
    for key in ('empty_masks_kept','nonempty_below_512_refined','patches'):
        writer.add_scalar(f'coverage/{key}',metrics[key],epoch)
    writer.add_scalar('timing/evaluation_seconds',metrics['seconds'],epoch)
    writer.flush()


@torch.inference_mode()
def evaluate_native(model,dataset,c,loss_fn,writer=None,epoch=0,export=None):
    model.eval();meter=PairedMetrics(c['boundary_tolerance_pixels'])
    sums=dict(loss=0.,bce=0.,texture=0.);loss_count=0;empty=0;tiny=0;records=[]
    device=next(model.parameters()).device
    start=time.monotonic()
    visuals=set(np.random.default_rng(c['seed']).permutation(dataset.patch_ids)[:c['tensorboard_images']].tolist())
    for index in range(len(dataset)):
        sample=dataset.native(index);pid=sample['metadata']['patch_id']
        coarse=sample['coarse_mask'].numpy();target=sample['encoded_target']
        refined,probability=model.refine(sample['image'],coarse,seed=(c['seed']+pid)%(2**63))
        empty+=int(not coarse.any());tiny+=int(0<int(coarse.sum())<512)
        meter.update(coarse,refined,target,sample['coarse_probability'],probability)
        cropped=crop_triplet(sample,dataset.model_size,dataset.pad_width,False)
        batch={k:v[None].to(device) for k,v in cropped.items() if isinstance(v,torch.Tensor)}
        if batch['valid_mask'].any():
            generator=torch.Generator(device=device).manual_seed((c['seed']+pid)%(2**63))
            t=torch.tensor([pid%6],device=device)
            x=q_sample(batch['target'],batch['coarse_mask'],batch['valid_mask'],t,generator)
            logits=model.denoise_model(torch.cat((batch['image'],x),1),t)
            _,comp=loss_fn(logits,batch['target'],batch['valid_mask'])
            if not all(np.isfinite(comp[k]) for k in sums):raise FloatingPointError(f'Invalid validation loss for {pid}')
            for key in sums:sums[key]+=comp[key]
            loss_count+=1
        if writer and pid in visuals:writer.add_image(f'predictions/patch_{pid}',panel(sample,refined,probability),epoch)
        if export is not None:
            patch_meter=PairedMetrics(c['boundary_tolerance_pixels']);patch_meter.update(coarse,refined,target,sample['coarse_probability'],probability)
            metrics=patch_meter.compute()
            record=dict(patch_id=pid,geographic_fold=sample['metadata']['geographic_fold'],empty_mask_kept=not coarse.any(),area_bypass=False)
            for name in ('coarse','refined'):
                for key in ('iou','gtc','recall','precision','ap','ar','boundary_iou'):record[f'{name}_{key}']=metrics[name][key]
                for scale in ('small','medium'):
                    for key in ('ap50','ar50'):record[f'{name}_{scale}_{key}']=metrics[name]['by_size'][scale][key]
            records.append(record)
            save_array(export['root']/'masks'/f'{pid}.npy',refined.astype(np.uint8))
            save_array(export['root']/'probabilities'/f'{pid}.npy',probability)
            save_json(export['root']/'metadata'/f'{pid}.json',dict(**sample['metadata'],**export['provenance'],
                      void_ignored=True,margin_to_background=True,area_thr=0,empty_mask_kept=not coarse.any(),
                      mask_sha256=digest(export['root']/'masks'/f'{pid}.npy'),probability_sha256=digest(export['root']/'probabilities'/f'{pid}.npy')))
        if (index+1)%50==0 or index+1==len(dataset):
            print(f'evaluation epoch={epoch} patch={index+1}/{len(dataset)} elapsed={time.monotonic()-start:.1f}s',flush=True)
    metrics=meter.compute();metrics.update({k:v/max(loss_count,1) for k,v in sums.items()})
    metrics.update(loss_patches=loss_count,empty_masks_kept=empty,nonempty_below_512_refined=tiny,
                   patches=len(dataset),seconds=time.monotonic()-start)
    if not loss_count:raise ValueError('No valid evaluation pixels')
    if writer:log_metrics(writer,metrics,epoch)
    return metrics,records


def train_epoch(model,loader,opt,scaler,loss_fn,c,epoch,writer,global_step):
    device=next(model.parameters()).device
    model.train();opt.zero_grad(set_to_none=True)
    sums=dict(loss=0.,bce=0.,texture=0.);count=0;valid_batches=0;window_valid=False
    sums={key:0. for key in getattr(loss_fn,'component_names',sums)}
    amp=c['amp'] and device.type=='cuda'
    start=time.monotonic()
    for index,batch in enumerate(loader):
        batch={k:v.to(device) for k,v in batch.items() if isinstance(v,torch.Tensor)}
        b=batch['image'].shape[0];t=torch.randint(0,6,(b,),device=device)
        x=q_sample(batch['target'],batch['coarse_mask'],batch['valid_mask'],t)
        with torch.autocast(device.type,enabled=amp):logits=model.denoise_model(torch.cat((batch['image'],x),1),t)
        if getattr(loss_fn,'requires_original_coarse',False):
            loss,comp=loss_fn(logits,batch['target'],batch['valid_mask'],batch['coarse_mask'])
        else:loss,comp=loss_fn(logits,batch['target'],batch['valid_mask'])
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
        weight=accumulation_weight(b,index,len(loader.dataset),c['batch_size'],c['accumulation_steps'])
        if comp['valid_pixels']:
            scaler.scale(loss*weight).backward();valid_batches+=1;window_valid=True
        count+=b
        for key in sums:
            sums[key]+=comp[key]*b
            writer.add_scalar(f'loss/{key}',comp[key],global_step+index+1)
        if (index+1)%c['accumulation_steps']==0 or index+1==len(loader):
            if window_valid:
                scaler.unscale_(opt)
                norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],c['grad_clip'])
                if not amp and not torch.isfinite(norm):raise FloatingPointError('Nonfinite gradients')
                scaler.step(opt);scaler.update()
            opt.zero_grad(set_to_none=True);window_valid=False
        if (index+1)%25==0 or index+1==len(loader):
            print(f'train epoch={epoch} batch={index+1}/{len(loader)} loss={comp["loss"]:.5f} elapsed={time.monotonic()-start:.1f}s',flush=True)
    if not valid_batches:raise ValueError('No valid training pixels')
    return {**{k:v/count for k,v in sums.items()},'seconds':time.monotonic()-start},global_step+len(loader)


def train(run,c):
    validate_config(c)
    if (run/'training_summary.json').exists():return json.loads((run/'training_summary.json').read_text())
    device=torch.device(c['device']);torch.set_num_threads(c['cpu_threads'])
    random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=SegRefinerLR(c['initial_checkpoint'],device,c['model_size'],c['pad_width'])
    controller=PlateauController(c['initial_stage'],c['unfreeze_on_plateau'],c['unfreeze_patience'],c['patience'],c['min_stage_epochs'],c['min_delta'])
    counts=configure_stage(model,controller.stage)
    opt=build_optimizer(model,c['learning_rate'],c['encoder_learning_rate'],c['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2,min_lr=1e-7)
    scaler=torch.amp.GradScaler('cuda',enabled=c['amp'] and device.type=='cuda')
    loss_fn=DenoisingLoss(c['texture_weight']).to(device)
    generator=torch.Generator().manual_seed(c['seed'])
    start=0;best_epoch=0;best_state=None;global_step=0;history=[]
    latest=run/'last_checkpoint.pt'
    if latest.exists():
        state=torch.load(latest,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']);controller.__dict__.update(state['controller'])
        counts=configure_stage(model,controller.stage);opt.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
        restore_rng(state['rng'],generator)
        start,best_epoch,best_state,global_step,history=state['epoch'],state['best_epoch'],state['best_state'],state['global_step'],state['history']
        save_checkpoint(run/'best_model.pth',best_state)
        del state
        print(f'Resuming at epoch {start+1}, stage {controller.stage}',flush=True)
    ds=dataset_for(run,c,'train',True);train_eval=dataset_for(run,c,'train');val=dataset_for(run,c,'val')
    loader=DataLoader(ds,batch_size=c['batch_size'],sampler=RandomSampler(ds,generator=generator),num_workers=0,
                      pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(c['seed']))
    writers={s:SummaryWriter(str(run/'tensorboard'/s),purge_step=start+1 if latest.exists() else None) for s in ('train','val')}
    batch_writer=SummaryWriter(str(run/'tensorboard/train_batches'),purge_step=global_step+1 if latest.exists() else None)
    def snapshot(epoch):
        save_checkpoint(latest,dict(epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),controller=vars(controller).copy(),best_epoch=best_epoch,best_state=best_state,
            rng=capture_rng(generator),global_step=global_step,history=history))
        save_json(run/'history.json',history)
    def assessment(epoch):
        return {s:evaluate_native(model,d,c,loss_fn,writers[s],epoch)[0] for s,d in [('train',train_eval),('val',val)]}
    try:
        if not latest.exists():
            baseline=assessment(0)
            controller.best=.5*(baseline['val']['refined']['iou']+baseline['val']['refined']['boundary_iou'])
            scheduler.step(controller.best)
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            save_checkpoint(run/'best_model.pth',best_state)
            save_json(run/'baseline_metrics.json',baseline)
            history.append(dict(epoch=0,event='pretrained_baseline',**baseline));snapshot(0)
        epoch=start
        already_stopped=bool(history and history[-1].get('action')=='stop')
        for epoch in ([] if already_stopped else range(start+1,c['epochs']+1)):
            if hasattr(ds,'set_epoch'):ds.set_epoch(epoch)
            print(f'SegRefiner epoch {epoch}/{c["epochs"]}, stage {controller.stage}',flush=True)
            epoch_start=time.monotonic();stage_used=controller.stage
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
            optimization,global_step=train_epoch(model,loader,opt,scaler,loss_fn,c,epoch,batch_writer,global_step)
            result=assessment(epoch);score=.5*(result['val']['refined']['iou']+result['val']['refined']['boundary_iou'])
            improved,action=controller.update(score,epoch);scheduler.step(score)
            if improved:
                best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if action=='unfreeze':counts=configure_stage(model,controller.stage);scheduler.num_bad_epochs=0
            for group in opt.param_groups:writers['train'].add_scalar('optimizer/lr_'+group['name'],group['lr'],epoch)
            for key,value in optimization.items():writers['train'].add_scalar('optimization/'+key,value,epoch)
            writers['train'].add_scalar('model/trainable_parameters',counts['trainable'],epoch)
            if device.type=='cuda':writers['train'].add_scalar('gpu/peak_memory_gib',torch.cuda.max_memory_allocated()/2**30,epoch)
            history.append(dict(epoch=epoch,stage_trained=stage_used,next_stage=controller.stage,action=action,best_epoch=best_epoch,
                                best_score=controller.best,optimization=optimization,seconds=time.monotonic()-epoch_start,**result))
            snapshot(epoch)
            if improved:save_checkpoint(run/'best_model.pth',best_state)
            save_json(run/'progress.json',dict(epoch=epoch,best_epoch=best_epoch,best_score=controller.best,stage=controller.stage,action=action,updated_at=time.time()))
            print(f'epoch={epoch} val_IoU={result["val"]["refined"]["iou"]:.5f} score={score:.5f} best_epoch={best_epoch} action={action}',flush=True)
            if action=='stop':break
        summary=dict(completed_epoch=epoch,best_epoch=best_epoch,best_score=controller.best,final_stage=controller.stage,test_evaluated=False,
                     training_source=c.get('training_source','oof'),training_samples_per_epoch=len(ds),
                     initial_checkpoint_sha256=digest(c['initial_checkpoint']))
        save_json(run/'training_summary.json',summary)
        return summary
    finally:
        for writer in writers.values():writer.close()
        batch_writer.close()


def test(run,c):
    if c.get('training_source','oof')!='oof':raise ValueError('Test evaluation is reserved for the final OOF stage')
    if not (run/'training_summary.json').exists():raise ValueError('Training/checkpoint selection must finish before test')
    if (run/'test/metrics.json').exists():return json.loads((run/'test/metrics.json').read_text())
    torch.set_num_threads(c['cpu_threads'])
    model=SegRefinerLR(c['initial_checkpoint'],c['device'],c['model_size'],c['pad_width'])
    model.load_state_dict(torch.load(run/'best_model.pth',map_location='cpu',weights_only=True),strict=True)
    loss_fn=DenoisingLoss(c['texture_weight']).to(c['device'])
    summary=json.loads((run/'training_summary.json').read_text());data=dataset_for(run,c,'test')
    output=run/'test';output.mkdir(exist_ok=True)
    provenance=dict(refiner_checkpoint_sha256=digest(run/'best_model.pth'),refiner_source_sha256=digest(run/'source_provenance.json'),
                    coarse_run=str(c['coarse_run']),initial_checkpoint_sha256=digest(c['initial_checkpoint']),best_epoch=summary['best_epoch'])
    with SummaryWriter(str(run/'tensorboard/test')) as writer:
        metrics,rows=evaluate_native(model,data,c,loss_fn,writer,summary['best_epoch'],dict(root=output,provenance=provenance))
    with (output/'per_patch.csv').open('w',newline='') as stream:
        csv_writer=csv.DictWriter(stream,fieldnames=list(rows[0]));csv_writer.writeheader();csv_writer.writerows(rows)
    report=dict(metrics=metrics,**provenance,completed_at=time.time())
    save_json(output/'metrics.json',report)
    return report
