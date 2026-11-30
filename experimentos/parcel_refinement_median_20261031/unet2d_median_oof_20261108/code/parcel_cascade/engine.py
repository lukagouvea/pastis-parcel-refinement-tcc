from pathlib import Path
import json
import math
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader,RandomSampler
from torch.utils.tensorboard import SummaryWriter
from parcel_hrnet.engine import digest,save_json,save_array,save_checkpoint
from parcel_segrefiner.legacy_state import capture_rng,restore_rng
from parcel_segrefiner.metrics import PairedMetrics
from parcel_segrefiner.pilot import confidence_diagnostics
from parcel_segrefiner.training import panel
from .data import CascadeDataset
from .model import build_model
from .losses import CascadeLoss,LOSSES
from .pipeline import score


def seed(value):
    random.seed(value);np.random.seed(value);torch.manual_seed(value)


def log_metrics(writer,metrics,step):
    for kind in ('coarse','refined'):
        for key in ('iou','recall','precision','gtc','ap','ar','boundary_iou'):
            if metrics[kind][key] is not None:writer.add_scalar(f'metrics/{kind}/{key}',metrics[kind][key],step)
        for size,values in metrics[kind]['by_size'].items():
            for key,value in values.items():writer.add_scalar(f'objects/{kind}/{size}/{key}',value,step)
    for key,value in metrics['loss_components'].items():writer.add_scalar('loss/'+key,value,step)
    for key,value in metrics['gains'].items():
        if value is not None:writer.add_scalar('gain/'+key,value,step)
    writer.add_scalar('coverage/patches',metrics['patches'],step);writer.flush()


@torch.inference_mode()
def evaluate(model,dataset,criterion,c,writer=None,epoch=0,output=None):
    model.eval();device=next(model.parameters()).device;meter=PairedMetrics(c['boundary_tolerance_pixels'])
    sums={};count=0;records=[];diagnostic_sums={};changed=valid_pixels=0;diagnostic_count=0;empty=0
    visuals=set(np.random.default_rng(c['seed']).permutation(dataset.patch_ids)[:c['tensorboard_images']].tolist())
    start=time.monotonic()
    for i in range(len(dataset)):
        sample=dataset.native(i);pid=sample['metadata']['patch_id'];coarse=sample['coarse_mask'].numpy()
        image=sample['model_image'][None].to(device);coarse_input=sample['coarse_mask'][None,None].float().to(device)*2-1
        target=sample['target'][None,None].float().to(device);valid=sample['valid_mask'][None,None].to(device)
        with torch.autocast(device.type,enabled=c['amp'] and device.type=='cuda'):outputs=model(image,coarse_input)
        loss,parts=criterion(outputs,target,valid)
        if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite evaluation loss {pid}')
        if parts['valid_pixels']:
            count+=1
            for key,value in parts.items():
                if key!='valid_pixels':sums[key]=sums.get(key,0.)+value
        probability=outputs['out_224'][0,0].float().sigmoid().cpu().numpy()
        # Native direct inference processes every patch, including empty coarse.
        refined=probability>=.5;empty+=int(not coarse.any())
        meter.update(coarse,refined,sample['encoded_target'],sample['coarse_probability'],probability)
        if output is not None:
            diagnostic=confidence_diagnostics(coarse,refined,sample['encoded_target'],sample['coarse_probability'],probability)
            changed+=diagnostic['changed_valid_pixels'];valid_pixels+=diagnostic['valid_pixels']
            if diagnostic['valid_pixels']:
                diagnostic_count+=1
                for key,value in diagnostic.items():
                    if key.endswith('_ap50'):diagnostic_sums[key]=diagnostic_sums.get(key,0.)+value
            save_array(output/'masks'/f'{pid}.npy',refined.astype(np.uint8));save_array(output/'probabilities'/f'{pid}.npy',probability)
            save_json(output/'metadata'/f'{pid}.json',dict(**sample['metadata'],input_mode=dataset.mode,void_ignored=True,margin_to_background=True,
                      mask_sha256=digest(output/'masks'/f'{pid}.npy'),probability_sha256=digest(output/'probabilities'/f'{pid}.npy')))
            records.append(dict(patch_id=pid,geographic_fold=sample['metadata']['geographic_fold'],**diagnostic))
        if writer and pid in visuals:writer.add_image(f'predictions/patch_{pid}',panel(sample,refined,probability),epoch)
        if (i+1)%64==0 or i+1==len(dataset):print(f'eval epoch={epoch} patch={i+1}/{len(dataset)} seconds={time.monotonic()-start:.1f}',flush=True)
    if not count:raise ValueError('Evaluation has no valid pixels')
    result=meter.compute();result.update(loss_components={key:value/count for key,value in sums.items()},patches=len(dataset),seconds=time.monotonic()-start,empty_coarses_processed=empty)
    if output is not None:
        result['confidence_diagnostics']={key:value/max(diagnostic_count,1) for key,value in diagnostic_sums.items()}
        result['confidence_diagnostics'].update(changed_valid_pixels=changed,valid_pixels=valid_pixels,changed_fraction=changed/max(valid_pixels,1))
        save_json(output/'per_patch_diagnostics.json',records);save_json(output/'metrics.json',result)
    if writer:log_metrics(writer,result,epoch)
    return result


def train_epoch(model,loader,optimizer,scaler,criterion,c,writer,step):
    device=next(model.parameters()).device;model.train();sums={};examples=updates=skipped=0;start=time.monotonic()
    if hasattr(loader.dataset,'set_epoch'):loader.dataset.set_epoch(step//len(loader)+1)
    for index,batch in enumerate(loader):
        batch={k:v.to(device) for k,v in batch.items() if isinstance(v,torch.Tensor)}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type,enabled=c['amp'] and device.type=='cuda'):outputs=model(batch['image'],batch['coarse_mask'])
        loss,parts=criterion(outputs,batch['target'],batch['valid_mask'])
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite Cascade training loss')
        if parts['valid_pixels']:
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),c['grad_clip'])
            if torch.isfinite(norm):updates+=1
            else:
                skipped+=1
                if not scaler.is_enabled():raise FloatingPointError('Nonfinite Cascade gradient')
            scaler.step(optimizer);scaler.update()
        size=batch['image'].shape[0];examples+=size;step+=1
        for key,value in parts.items():
            if key!='valid_pixels':
                sums[key]=sums.get(key,0.)+value*size;writer.add_scalar('loss/'+key,value,step)
        if (index+1)%50==0 or index+1==len(loader):print(f'train batch={index+1}/{len(loader)} loss={parts["loss"]:.5f} seconds={time.monotonic()-start:.1f}',flush=True)
    if not updates:raise RuntimeError('No finite optimizer updates in epoch')
    writer.add_scalar('optimizer/skipped_steps',skipped,step);writer.add_scalar('optimizer/amp_scale',scaler.get_scale(),step)
    return dict(loss_components={k:v/examples for k,v in sums.items()},updates=updates,skipped_steps=skipped,seconds=time.monotonic()-start),step


def train_candidate(campaign,candidate,full=False):
    settings=json.loads((campaign/'config.json').read_text());c=settings['training'];splits=json.loads((campaign/'split_manifest.json').read_text())
    synthetic=bool(settings.get('synthetic_ablation'))
    validation_signature=None
    if settings.get('validation_hrnet_reference'):
        from .strict_coarse import verify_validation_cache
        verify_validation_cache(campaign)
        validation_signature=digest(campaign/'validation_coarse_provenance.json')
    if synthetic:
        from .synthetic import dataset_for_training,selection_score,finalize,verify_completed,synthetic_candidates
        if candidate not in synthetic_candidates(settings):raise ValueError('Prepared synthetic candidate required')
        if full and candidate not in json.loads((campaign/'selection.json').read_text())['winners']:
            raise ValueError('Full training requires a validation-selected candidate')
        if any(row['fold'] not in (1,2,3) for row in splits['train']) or any(row['fold']!=4 for key in ('val_subset','val_full') for row in splits[key]):
            raise ValueError('Synthetic experiment cannot use test folds')
    run=campaign/('full' if full else 'trials')/candidate['name'];run.mkdir(parents=True,exist_ok=True)
    if (run/'summary.json').exists():
        result=json.loads((run/'summary.json').read_text())
        if not synthetic:return result
        if (run/'completion.json').exists():verify_completed(run,result);return result
    c={**c,'epochs':settings['full_epochs'] if full else settings['pilot_epochs']}
    save_json(run/'config.json',dict(**c,candidate=candidate,full_training=full,initial_checkpoint=settings['initial_checkpoint']))
    torch.set_num_threads(c['cpu_threads']);seed(c['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device=torch.device(c['device']);model=build_model(settings['initial_checkpoint'],candidate['input'],device)
    # Expansion uses different numbers of random draws; reset augmentation RNG
    # after strict pretrained construction for fair paired RGB/ten-band trials.
    seed(c['seed'])
    criterion=CascadeLoss(candidate['loss']).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=c['milestones'],gamma=.1)
    scaler=torch.amp.GradScaler('cuda',enabled=c['amp'] and device.type=='cuda',init_scale=1024.)
    generator=torch.Generator().manual_seed(c['seed'])
    def dataset(key,augment=False):return CascadeDataset(settings.get('validation_coarse_run',settings['coarse_run']) if key.startswith('val_') else settings['coarse_run'],splits[key],candidate['input'],augment,
                                                        photometric=c.get('photometric'),seed=c['seed'],input_run=settings['coarse_run'])
    train=dataset_for_training(settings,candidate,splits['train']) if synthetic else dataset('train',True)
    validation=dataset('val_full' if full else 'val_subset')
    loader=DataLoader(train,batch_size=c['batch_size'],sampler=RandomSampler(train,generator=generator),num_workers=0,
                      pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(c['seed']))
    history=[];best_epoch=0;best_score=-float('inf');best_state=None;wait=0;step=0;first=1
    latest=run/'last_checkpoint.pt'
    if latest.exists():
        checkpoint=torch.load(latest,map_location='cpu',weights_only=False)
        if synthetic and checkpoint.get('candidate')!=candidate:raise ValueError('Wrong synthetic checkpoint candidate')
        if checkpoint.get('validation_source_sha256')!=validation_signature:raise ValueError('Checkpoint validation source changed')
        model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer']);scheduler.load_state_dict(checkpoint['scheduler']);scaler.load_state_dict(checkpoint['scaler'])
        restore_rng(checkpoint['rng'],generator);history=checkpoint['history'];best_state=checkpoint['best_state']
        best_epoch=checkpoint['best_epoch'];best_score=checkpoint['best_score'];wait=checkpoint['wait'];step=checkpoint['step'];first=checkpoint['epoch']+1
        save_checkpoint(run/'best_model.pth',best_state);del checkpoint
    tb=campaign/'tensorboard'/('full' if full else 'trials')/candidate['name']
    val_writer=SummaryWriter(str(tb/('val_full' if full else 'val_subset')),purge_step=first if latest.exists() else None)
    writer=SummaryWriter(str(tb/'train_batches'),purge_step=step+1 if latest.exists() else None)
    def snapshot(epoch):
        if not settings.get('smoke_test'):
            save_checkpoint(latest,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
                rng=capture_rng(generator),history=history,best_state=best_state,best_epoch=best_epoch,best_score=best_score,wait=wait,step=step,epoch=epoch,candidate=candidate,
                validation_source_sha256=validation_signature))
        save_json(run/'history.json',history)
    def metric_score(metrics):return selection_score(metrics) if synthetic else score(metrics)
    def assessment(epoch):
        output=run/('validation_epochs' if full else 'validation_subset')/f'epoch_{epoch:02d}' if synthetic else None
        metrics=evaluate(model,validation,criterion,c,val_writer,epoch,output)
        if synthetic:val_writer.add_scalar('selection/ap50_hrnet_scores',metric_score(metrics),epoch)
        return metrics
    start=time.monotonic()
    try:
        if not latest.exists():
            baseline=assessment(0);best_score=metric_score(baseline)
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};save_checkpoint(run/'best_model.pth',best_state)
            history.append(dict(epoch=0,validation=baseline));snapshot(0)
        for epoch in range(first,c['epochs']+1):
            if full and wait>=c['patience']:break
            print(f'{candidate["name"]} epoch={epoch}/{c["epochs"]} full={full}',flush=True)
            optimization,step=train_epoch(model,loader,optimizer,scaler,criterion,c,writer,step)
            metrics=assessment(epoch)
            improved=metric_score(metrics)>best_score+c['min_delta']
            wait=0 if improved else wait+1
            if improved:
                best_epoch=epoch;best_score=metric_score(metrics);best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            scheduler.step();writer.add_scalar('optimizer/learning_rate',optimizer.param_groups[0]['lr'],step)
            history.append(dict(epoch=epoch,optimization=optimization,validation=metrics,best_epoch=best_epoch,best_score=best_score))
            snapshot(epoch)
            if improved:save_checkpoint(run/'best_model.pth',best_state)
            save_json(run/'progress.json',dict(epoch=epoch,best_epoch=best_epoch,best_score=best_score,wait=wait,phase='training',updated_at=time.time()))
        model.load_state_dict(best_state)
        with SummaryWriter(str(tb/'confirmation')) as confirmation:
            final=evaluate(model,dataset('val_full'),criterion,c,confirmation,best_epoch,run/'validation_full')
        result=dict(**candidate,validation=final,best_epoch=best_epoch,completed_epoch=history[-1]['epoch'],full_training=full,
                    checkpoint_sha256=digest(run/'best_model.pth'),test_evaluated=False,seconds=time.monotonic()-start)
        if synthetic:
            if validation_signature is not None:result['validation_source_sha256']=validation_signature
            result.update(optimizer_updates=sum(row.get('optimization',{}).get('updates',0) for row in history),
                          skipped_optimizer_steps=sum(row.get('optimization',{}).get('skipped_steps',0) for row in history),
                          attempted_batches=step,
                          batches_per_epoch=len(loader))
            result=finalize(campaign,run,settings,candidate,dataset('val_full'),result)
        else:save_json(run/'summary.json',result)
        save_json(run/'progress.json',dict(phase='trained',best_epoch=best_epoch,updated_at=time.time()))
        return result
    finally:writer.close();val_writer.close()


def preflight(campaign):
    settings=json.loads((campaign/'config.json').read_text());c=settings['training'];splits=json.loads((campaign/'split_manifest.json').read_text())
    report=campaign/'preflight.json'
    if report.exists():return json.loads(report.read_text())
    device=torch.device(c['device']);torch.set_num_threads(c['cpu_threads']);results=[];reference=None
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    for mode in settings['inputs']:
        seed(c['seed']);model=build_model(settings['initial_checkpoint'],mode,device)
        data=CascadeDataset(settings['coarse_run'],splits['train'][:c['batch_size']],mode)
        batch=next(iter(DataLoader(data,batch_size=c['batch_size'])))
        batch={k:v.to(device) for k,v in batch.items() if isinstance(v,torch.Tensor)}
        model.eval()
        with torch.inference_mode():initial=model(batch['image'][:1],batch['coarse_mask'][:1])['out_224'].cpu().clone()
        if reference is None:reference=initial
        elif not torch.allclose(reference,initial,atol=2e-5,rtol=1e-5):raise ValueError('RGB and ten-band initialization differ')
        optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
        scaler=torch.amp.GradScaler('cuda',enabled=c['amp'] and device.type=='cuda',init_scale=1024.)
        for loss_name in settings['losses']:
            criterion=CascadeLoss(loss_name).to(device);optimizer.zero_grad(set_to_none=True);model.train()
            if device.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            with torch.autocast(device.type,enabled=c['amp'] and device.type=='cuda'):outputs=model(batch['image'],batch['coarse_mask'])
            loss,parts=criterion(outputs,batch['target'],batch['valid_mask'])
            if not torch.isfinite(loss):raise FloatingPointError(f'Preflight loss {mode}/{loss_name}')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),c['grad_clip'])
            if not torch.isfinite(norm):raise FloatingPointError(f'Preflight gradients {mode}/{loss_name}')
            extra_gradient=None
            if mode=='10bands':
                extra_gradient=float(model.feats.conv1.weight.grad[:,[3,4,5,6,7,8,9]].abs().sum())
                if extra_gradient<=0:raise ValueError('Additional bands are not learning')
            scaler.step(optimizer);scaler.update()
            if device.type=='cuda':torch.cuda.synchronize()
            seconds=time.monotonic()-start
            val=CascadeDataset(settings['coarse_run'],splits['val_subset'][:1],mode)
            with SummaryWriter(str(campaign/'tensorboard/preflight'/mode/loss_name)) as writer:
                for key,value in parts.items():
                    if key!='valid_pixels':writer.add_scalar('optimization/'+key,value,1)
                metrics=evaluate(model,val,criterion,c,writer,1)
            result=dict(input=mode,loss=loss_name,loss_components=parts,gradient_norm=float(norm),extra_band_gradient=extra_gradient,
                        batch_examples=len(data),train_step_seconds=seconds,evaluation_patch_seconds=metrics['seconds'],
                        peak_memory_gib=torch.cuda.max_memory_allocated()/2**30 if device.type=='cuda' else 0)
            results.append(result);save_json(campaign/'preflight_progress.json',dict(completed=len(results),results=results))
            print('PREFLIGHT',result,flush=True)
        del model,optimizer,scaler,outputs,loss,criterion,batch
        if device.type=='cuda':torch.cuda.empty_cache()
    result=dict(valid=True,rgb_initial_equivalence=True,all_losses_finite=True,results=results,test_evaluated=False)
    save_json(report,result);return result


def final_test(campaign,candidate):
    settings=json.loads((campaign/'config.json').read_text());c=settings['training']
    selection=json.loads((campaign/'selection.json').read_text())
    if candidate not in selection['winners']:raise ValueError('Test requires a validation-selected candidate')
    run=campaign/'full'/candidate['name'];summary=json.loads((run/'summary.json').read_text())
    if not summary['full_training']:raise ValueError('Test requires completed full training')
    if settings.get('synthetic_ablation'):
        from .synthetic import verify_completed
        verify_completed(run,summary)
    checkpoint=run/'best_model.pth'
    if digest(checkpoint)!=summary['checkpoint_sha256']:raise ValueError('Selected full checkpoint changed')
    # Test inputs are opened and checked only now, after validation selection
    # and full training. Earlier stages only carry their pre-existing hashes.
    proof=json.loads((campaign/'test_input_provenance.json').read_text())
    for relative,expected in proof['files'].items():
        if digest(Path(settings['coarse_run'])/relative)!=expected:raise ValueError('Test input changed: '+relative)
    splits=json.loads((campaign/'split_manifest.json').read_text())
    if settings.get('validation_hrnet_reference'):
        for row in splits['test']:
            meta=json.loads((Path(settings['coarse_run'])/f'coarse/official_out_of_fold/metadata/{row["patch_id"]}.json').read_text())
            if row['fold']!=5 or meta['geographic_fold']!=5 or meta['folds']!=dict(train=[1,2,3],val=[4],test=[5]):
                raise ValueError('Test HRNet must use train123/val4/test5')
    def audit_outputs():
        expected_ids={row['patch_id'] for row in splits['test']}
        if {int(p.stem) for p in (run/'test/masks').glob('*.npy')}!=expected_ids:raise ValueError('Test output coverage mismatch')
        for pid in expected_ids:
            p=run/'test';meta=json.loads((p/f'metadata/{pid}.json').read_text())
            mask=np.load(p/f'masks/{pid}.npy');prob=np.load(p/f'probabilities/{pid}.npy')
            if not np.array_equal(mask,prob>=.5) or not np.isfinite(prob).all() or (prob<0).any() or (prob>1).any():raise ValueError('Invalid test probabilities')
            if digest(p/f'masks/{pid}.npy')!=meta['mask_sha256'] or digest(p/f'probabilities/{pid}.npy')!=meta['probability_sha256']:raise ValueError('Test export changed')
    if (run/'test/provenance_audit.json').exists():
        audit=json.loads((run/'test/provenance_audit.json').read_text())
        if not audit['valid'] or audit['refiner_checkpoint_sha256']!=digest(checkpoint) or audit['selection_sha256']!=digest(campaign/'selection.json') or audit['source_provenance_sha256']!=digest(campaign/'source_provenance.json'):
            raise ValueError('Saved test provenance no longer matches')
        if settings.get('synthetic_ablation') and (audit.get('metrics_sha256')!=digest(run/'test/metrics.json')
                or audit.get('diagnostics_sha256')!=digest(run/'test/per_patch_diagnostics.json')):
            raise ValueError('Saved test metrics changed')
        audit_outputs()
        return json.loads((run/'test/metrics.json').read_text())
    device=torch.device(c['device']);torch.set_num_threads(c['cpu_threads'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=build_model(settings['initial_checkpoint'],candidate['input'],device)
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False));criterion=CascadeLoss(candidate['loss']).to(device)
    dataset=CascadeDataset(settings['coarse_run'],splits['test'],candidate['input'])
    with SummaryWriter(str(campaign/'tensorboard/full'/candidate['name']/'test')) as writer:
        metrics=evaluate(model,dataset,criterion,c,writer,summary['best_epoch'],run/'test')
    audit_outputs()
    save_json(run/'test/provenance_audit.json',dict(valid=True,patches=len(dataset),refiner_checkpoint_sha256=digest(checkpoint),
              source_provenance_sha256=digest(campaign/'source_provenance.json'),selection_sha256=digest(campaign/'selection.json'),
              metrics_sha256=digest(run/'test/metrics.json'),diagnostics_sha256=digest(run/'test/per_patch_diagnostics.json')))
    return metrics
