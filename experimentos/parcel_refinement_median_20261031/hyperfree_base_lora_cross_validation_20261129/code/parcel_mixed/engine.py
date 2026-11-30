"""Common resumable fine-tuning with original backend math and fixed test scores."""
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader,RandomSampler
from torch.utils.tensorboard import SummaryWriter

from parcel_hrnet.engine import digest,save_json,save_checkpoint
from parcel_cascade.data import CascadeDataset
from parcel_cascade.model import build_model as build_cascade
from parcel_cascade.losses import CascadeLoss
from parcel_cascade.engine import evaluate as cascade_evaluate,train_epoch as cascade_epoch
from parcel_cascade.agnostic import setup
from parcel_segrefiner.model import SegRefinerLR
from parcel_segrefiner.data import SegRefinerDataset
from parcel_segrefiner.pilot import probe
from parcel_segrefiner.training import train_epoch as segrefiner_epoch
from parcel_segrefiner.legacy_optimization import configure_stage,build_optimizer,DenoisingLoss
from parcel_segrefiner.legacy_state import capture_rng,restore_rng
from parcel_segrefiner.epoch_logging import NullBatchWriter
from parcel_segrefiner.agnostic import geometry_score
from parcel_segrefiner.synthetic_search import score_full_validation
from .data import MixedCascade,MixedSegRefiner
from .campaign import read,verify_campaign,seal_outputs,verify_seal

MODELS=('cascade','segrefiner')


def components(c,name):
    initialization=c.get('initialization','synthetic')
    if initialization not in ('synthetic','upstream'):
        raise ValueError('Unknown initialization')
    if initialization=='upstream' and (name!='cascade' or c.get('warm_start') is not None):
        raise ValueError('Upstream Cascade initialization must not load a warm start')
    setup(c)
    if name=='cascade':
        model=build_cascade(c['initial_checkpoint'],'10bands',c['device'])
        criterion=CascadeLoss('bce').to(c['device'])
    elif name=='segrefiner':
        model=SegRefinerLR(c['initial_checkpoint'],c['device'],c['model_size'],c['pad_width'],image_channels=10)
        configure_stage(model,'decoder')
        criterion=DenoisingLoss(0.).to(c['device'])
    else:raise ValueError('Unknown model')
    if initialization=='synthetic':
        state=torch.load(c['warm_start'],map_location='cpu',weights_only=True)
        model.load_state_dict(state,strict=True)
        if not all(torch.equal(v.detach().cpu(),state[k]) for k,v in model.state_dict().items()):
            raise ValueError('Warm-start weights did not load exactly')
        del state
    if name=='cascade':optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    else:optimizer=build_optimizer(model,c['learning_rate'],c['encoder_learning_rate'],c['weight_decay'],optimizer='adamw')
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=2,min_lr=1e-7)
    scaler=torch.amp.GradScaler('cuda',enabled=c['amp'] and torch.device(c['device']).type=='cuda',init_scale=1024.)
    # Initialization consumes different RNG draws; optimization starts from the declared seed.
    setup(c)
    return model,criterion,optimizer,scheduler,scaler


def dataset(root,name,split,mixed=False):
    settings=read(root/'config.json');c=settings['models'][name];rows=read(root/'split_manifest.json')[split]
    folds={'train':(1,2,3),'val':(4,),'test':(5,)}[split]
    if not rows or any(r['fold'] not in folds for r in rows):raise ValueError('Wrong geographic split')
    if mixed:
        if split!='train':raise ValueError('Only training may use mixtures')
        if name=='cascade':return MixedCascade(c['coarse_run'],rows,c['seed'])
        return MixedSegRefiner(c['coarse_run'],rows,c['seed'],model_size=c['model_size'],pad_width=c['pad_width'])
    if name=='cascade':return CascadeDataset(c['coarse_run'],rows,'10bands')
    return SegRefinerDataset(c['coarse_run'],rows,model_size=c['model_size'],pad_width=c['pad_width'],temporal_mode='median',image_channels=10)


def assess(name,model,data,criterion,c,epoch=0,output=None,writer=None,fold=4):
    if any(r['fold']!=fold for r in data.rows):raise ValueError('Unexpected evaluation fold')
    if name=='cascade':return cascade_evaluate(model,data,criterion,c,writer,epoch,output)
    return probe(model,data,c,criterion,writer,epoch,output,expected_fold=fold)


def optimize_epoch(name,model,loader,optimizer,scaler,criterion,c,epoch,step):
    loader.dataset.set_epoch(epoch)
    if name=='cascade':
        value,step=cascade_epoch(model,loader,optimizer,scaler,criterion,c,NullBatchWriter(),step)
        return {**value,'loss':value['loss_components']['loss']},step
    return segrefiner_epoch(model,loader,optimizer,scaler,criterion,c,epoch,NullBatchWriter(),step)


def verify_training(root,name):
    verify_campaign(root)
    run=root/'training'/name
    if not (run/'completion.json').exists():raise ValueError('Completed training required')
    verify_seal(run,root)
    result=read(run/'summary.json');c=read(root/'config.json')['models'][name];history=read(run/'history.json')
    if (read(run/'config.json')!=c or result['model']!=name or not result['warm_start_verified']
            or result['warm_start_sha256']!=digest(c['warm_start']) or result['best_checkpoint_sha256']!=digest(run/'best_model.pth')
            or result['test_evaluated'] or [r['epoch'] for r in history]!=list(range(result['completed_epoch']+1))):
        raise ValueError('Training identity/history changed')
    best=history[0]['score'];best_epoch=0;wait=0
    for row in history[1:]:
        if row['score']>best+c['min_delta']:best,best_epoch,wait=row['score'],row['epoch'],0
        else:wait+=1
    if (result['best_epoch']!=best_epoch or not np.isclose(result['selection_score'],best,atol=1e-12,rtol=0)
            or result['completed_epoch']>c['epochs']
            or (result['completed_epoch']<c['epochs'] and wait<c['patience'])):
        raise ValueError('Selected checkpoint/stopping differs from real validation history')
    expected={f'epoch_{epoch:02d}.json' for epoch in range(1,result['completed_epoch']+1)}
    if {p.name for p in (run/'synthetic_epochs').glob('*.json')}!=expected:
        raise ValueError('Incomplete per-epoch synthetic severity audit')
    ids={r['patch_id'] for r in read(root/'split_manifest.json')['train']}
    for epoch in range(1,result['completed_epoch']+1):
        audit=read(run/f'synthetic_epochs/epoch_{epoch:02d}.json');records=audit['records']
        if (len(records)!=len(ids) or {r['patch_id'] for r in records}!=ids
                or any(r['epoch']!=epoch for r in records) or audit['summary']['patches']!=len(ids)):
            raise ValueError('Synthetic severity audit lost actual patch/epoch coverage')
    return result


def train(root,name):
    root=Path(root);settings=verify_campaign(root);c=settings['models'][name]
    run=root/'training'/name;run.mkdir(parents=True,exist_ok=True)
    if (run/'completion.json').exists():return verify_training(root,name)
    if (run/'config.json').exists() and read(run/'config.json')!=c:raise ValueError('Training config changed')
    save_json(run/'config.json',c)
    model,criterion,optimizer,scheduler,scaler=components(c,name)
    generator=torch.Generator().manual_seed(c['seed'])
    data=dataset(root,name,'train',True);val=dataset(root,name,'val')
    loader=DataLoader(data,batch_size=c['batch_size'],sampler=RandomSampler(data,generator=generator),num_workers=0,
                      pin_memory=torch.device(c['device']).type=='cuda',generator=torch.Generator().manual_seed(c['seed']))
    first,step,best_epoch,wait=1,0,0,0;best=-math.inf;history=[];best_state=None
    latest=run/'last_checkpoint.pt'
    if latest.exists():
        saved=torch.load(latest,map_location='cpu',weights_only=False)
        if saved['config_sha256']!=digest(run/'config.json') or saved['source_sha256']!=digest(root/'source_provenance.json'):
            raise ValueError('Resume config/source changed')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        restore_rng(saved['rng'],generator)
        first,step,history=saved['epoch']+1,saved['step'],saved['history']
        best,best_epoch,best_state,wait=saved['best_score'],saved['best_epoch'],saved['best_state'],saved['wait'];del saved
        save_checkpoint(run/'best_model.pth',best_state)
    def snapshot(epoch):
        save_checkpoint(latest,dict(epoch=epoch,step=step,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),rng=capture_rng(generator),history=history,best_score=best,best_epoch=best_epoch,best_state=best_state,wait=wait,
            config_sha256=digest(run/'config.json'),source_sha256=digest(root/'source_provenance.json')))
        save_json(run/'history.json',history)
    started=time.monotonic()
    with SummaryWriter(str(root/f'tensorboard/{name}/validation'),purge_step=first if latest.exists() else None) as val_writer, \
         SummaryWriter(str(root/f'tensorboard/{name}/optimization'),purge_step=first if latest.exists() else None) as writer:
        if not latest.exists():
            metric=assess(name,model,val,criterion,c,writer=val_writer);best=geometry_score(metric);scheduler.step(best)
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};save_checkpoint(run/'best_model.pth',best_state)
            history.append(dict(epoch=0,score=best,validation=metric,best_epoch=0));snapshot(0)
        for epoch in range(first,c['epochs']+1):
            if wait>=c['patience']:break
            print(f'MIXED {name} epoch={epoch}/{c["epochs"]} OOF={len(data.rows)*4} synthetic={len(data.rows)}',flush=True)
            optimization,step=optimize_epoch(name,model,loader,optimizer,scaler,criterion,c,epoch,step)
            if set(data.synthetic_records)!={r['patch_id'] for r in data.rows}:
                raise ValueError('Optimization did not consume every synthetic patch exactly as scheduled')
            records=[data.synthetic_records[pid] for pid in sorted(data.synthetic_records)]
            severity=dict(patches=len(records),accepted=sum(r['in_band'] for r in records),
                fallbacks=sum(not r['in_band'] for r in records),mean_iou=float(np.mean([r['iou'] for r in records])),
                mean_fp_fraction=float(np.mean([r['fp_fraction'] for r in records])))
            # Commit the audit before the checkpoint so resume cannot skip an unaudited epoch.
            save_json(run/f'synthetic_epochs/epoch_{epoch:02d}.json',dict(summary=severity,records=records))
            metric=assess(name,model,val,criterion,c,epoch,writer=val_writer);value=geometry_score(metric)
            improved=value>best+c['min_delta'];wait=0 if improved else wait+1
            if improved:
                best,best_epoch=value,epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            scheduler.step(value)
            writer.add_scalar('loss/online_epoch_mean',optimization['loss'],epoch)
            writer.add_scalar('synthetic/native_mean_iou',severity['mean_iou'],epoch)
            writer.add_scalar('synthetic/fallbacks',severity['fallbacks'],epoch)
            for j,group in enumerate(optimizer.param_groups):writer.add_scalar(f'optimizer/lr_group{j}',group['lr'],epoch)
            val_writer.add_scalar('selection/mean_iou_boundary_iou',value,epoch)
            history.append(dict(epoch=epoch,optimization=optimization,validation=metric,score=value,best_epoch=best_epoch,best_score=best,wait=wait,
                                source_counts=dict(unet2d_oof=len(data.rows)*4,synthetic_strong=len(data.rows)),synthetic_severity=severity))
            snapshot(epoch)
            if improved:save_checkpoint(run/'best_model.pth',best_state)
            save_json(run/'progress.json',dict(phase='training',epoch=epoch,best_epoch=best_epoch,wait=wait,score=value,updated_at=time.time()))
            print(f'MIXED RESULT {name} epoch={epoch} score={value:.6f} best_epoch={best_epoch} wait={wait}',flush=True)
        save_checkpoint(run/'last_model.pth',{k:v.detach().cpu() for k,v in model.state_dict().items()})
        model.load_state_dict(best_state)
        final=assess(name,model,val,criterion,c,best_epoch,run/'validation_best')
    save_json(run/'validation_best/metrics.json',final)
    if not np.isclose(geometry_score(final),best,rtol=0,atol=1e-12):raise ValueError('Best-checkpoint confirmation mismatch')
    result=dict(status='completed',model=name,completed_epoch=history[-1]['epoch'],best_epoch=best_epoch,selection_score=geometry_score(final),
        selection_metric='mean_iou_boundary_iou_real_oof',validation=final,best_checkpoint_sha256=digest(run/'best_model.pth'),
        warm_start_verified=True,warm_start_sha256=digest(c['warm_start']),training_samples_per_epoch=len(data),
        source_counts=dict(unet2d_oof=len(data.rows)*4,synthetic_strong=len(data.rows)),test_evaluated=False,
        indirect_test_fold_dependency=True,independent_outer_test=False,seconds_this_execution=time.monotonic()-started)
    save_json(run/'summary.json',result)
    seal_outputs(run,root,extras=['summary.json','config.json','history.json','best_model.pth','last_model.pth','last_checkpoint.pt'],folders=['validation_best','synthetic_epochs'])
    save_json(run/'progress.json',dict(phase='trained',epoch=result['completed_epoch'],best_epoch=best_epoch,updated_at=time.time()))
    return result


def require_both(root):
    if not all((root/f'training/{name}/completion.json').exists() for name in MODELS):
        raise ValueError('Both trainings must complete before test arrays are opened')
    return {name:verify_training(root,name) for name in MODELS}


def verify_test(root,name):
    summaries=require_both(root);run=root/'test'/name;verify_seal(run,root)
    from .campaign import verify_test_inputs
    verify_test_inputs(root)
    result=read(run/'summary.json')
    if (result['checkpoint_sha256']!=summaries[name]['best_checkpoint_sha256'] or result['model']!=name
            or result['patches']!=len(read(root/'split_manifest.json')['test']) or result.get('independent_outer_test') is not False):
        raise ValueError('Final test identity/provenance mismatch')
    return result


def test(root,name):
    root=Path(root);summaries=require_both(root)
    if (root/f'test/{name}/completion.json').exists():return verify_test(root,name)
    from .campaign import verify_test_inputs
    verify_test_inputs(root)
    c=read(root/'config.json')['models'][name];run=root/'test'/name;run.mkdir(parents=True,exist_ok=True)
    model,criterion,*_=components(c,name)
    model.load_state_dict(torch.load(root/f'training/{name}/best_model.pth',map_location='cpu',weights_only=True))
    data=dataset(root,name,'test')
    metrics=assess(name,model,data,criterion,c,summaries[name]['best_epoch'],run/'evaluation',fold=5)
    save_json(run/'evaluation/metrics.json',metrics)
    scores=score_full_validation(run,data,c,output_name='evaluation');scores.pop('selected_alpha',None)
    scores['selection']='Own confidence primary; original U-Net2D confidence fixed auxiliary; no test selection'
    if not np.isclose(scores['variants']['0']['all']['ap50'],metrics['refined']['ap'],rtol=0,atol=1e-12):raise ValueError('AP mismatch')
    ids={r['patch_id'] for r in data.rows}
    for folder in ['masks','probabilities']:
        if {int(p.stem) for p in (run/'evaluation'/folder).glob('*.npy')}!=ids:raise ValueError('Output coverage mismatch')
    for pid in ids:
        mask=np.load(run/f'evaluation/masks/{pid}.npy',allow_pickle=False);p=np.load(run/f'evaluation/probabilities/{pid}.npy',allow_pickle=False)
        if not np.array_equal(mask,p>=.5) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid probability/mask pair')
    result=dict(status='completed',model=name,patches=len(data),checkpoint_epoch=summaries[name]['best_epoch'],
        checkpoint_sha256=summaries[name]['best_checkpoint_sha256'],metrics=metrics,score_comparison=scores,
        primary_ap50_own=metrics['refined']['ap'],auxiliary_ap50_unet2d=scores['variants']['1']['all']['ap50'],
        indirect_test_fold_dependency=True,independent_outer_test=False)
    save_json(run/'summary.json',result)
    seal_outputs(run,root,extras=['summary.json'],folders=['evaluation'])
    return result
