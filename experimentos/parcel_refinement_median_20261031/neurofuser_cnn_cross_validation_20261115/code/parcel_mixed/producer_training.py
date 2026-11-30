"""Resumable Cascade BCE training, dual real validation and fixed final tests."""
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader,RandomSampler
from torch.utils.tensorboard import SummaryWriter

from parcel_hrnet.engine import digest,save_json,save_checkpoint
from parcel_cascade.data import CascadeDataset
from parcel_cascade.losses import CascadeLoss
from parcel_cascade.preservation import evaluate as diagnostic_evaluate
from parcel_segrefiner.legacy_state import capture_rng,restore_rng
from parcel_segrefiner.synthetic_search import score_full_validation
from .engine import components as original_components,optimize_epoch as original_optimize
from .producer_campaign import read,verify_campaign,verify_inputs,seal_outputs,verify_seal,verify_source_audit
from .producers import PRODUCERS,ProducerMixedCascade,source_audit
from parcel_cascade.folds import fold_spec
from parcel_segrefiner.data import SegRefinerDataset
from parcel_segrefiner.delineation_losses import ParcelDelineationLoss,OriginalErrorBCEEdgeLoss
from .producers import ProducerMixedSegRefiner


class DiagnosticBCE(CascadeLoss):
    """Adapt a selected objective to the coarse-aware diagnostic evaluator."""
    def __init__(self,name='bce'):super().__init__(name)
    def forward(self,outputs,target,valid,coarse):
        loss,parts=super().forward(outputs,target,valid)
        return loss,{**parts,'base_bce':parts['bce'],'preservation_penalty':0.}


def components(c,name):
    model,_,optimizer,scheduler,scaler=original_components(c,name)
    if name=='segrefiner':
        if c.get('loss')!='bce_edge':raise ValueError('Explicit SegRefiner BCE+Edge protocol required')
        criterion=segrefiner_criterion(c)
    else:criterion=CascadeLoss(c.get('loss','bce')).to(c['device'])
    return model,criterion,optimizer,scheduler,scaler


def segrefiner_criterion(c):
    weight=c.get('original_error_weight',1.)
    if weight==1.:return ParcelDelineationLoss(bce_weight=1.,edge_weight=1.).to(c['device'])
    return OriginalErrorBCEEdgeLoss(weight).to(c['device'])


def selection_score(metrics):
    if set(metrics)!=set(PRODUCERS):raise ValueError('Both real validation producers required')
    values=[metrics[p]['refined'][k] for p in PRODUCERS for k in ['iou','boundary_iou']]
    if any(v is None or not math.isfinite(v) for v in values):raise ValueError('Finite geometry scores required')
    return float(np.mean(values))


def real_dataset(root,split,producer):
    c=read(root/'config.json');rows=read(root/'split_manifest.json')[split]
    if producer not in PRODUCERS or split not in ['val','test']:raise ValueError('Real evaluation source required')
    if any(r['fold']!=fold_spec(c['training'].get('split_id',1))[split][0] for r in rows):raise ValueError('Unexpected evaluation fold')
    if c['training'].get('model','cascade')=='segrefiner':
        cfg=c['training']
        return SegRefinerDataset(c['producers']['unet2d'],rows,model_size=cfg['model_size'],pad_width=cfg['pad_width'],
            temporal_mode='median',image_channels=10,coarse_root=c['producers'][producer])
    return CascadeDataset(c['producers'][producer],rows,'10bands',input_run=c['producers']['unet2d'])


def evaluate_backend(model,data,c,epoch=0,**kwargs):
    if c.get('model','cascade')=='segrefiner':
        from .segrefiner_evaluation import evaluate
        return evaluate(model,data,segrefiner_criterion(c),c,epoch,**kwargs)
    return diagnostic_evaluate(model,data,DiagnosticBCE(c.get('loss','bce')),c,epoch,**kwargs)


def mixed_dataset(settings,rows):
    c=settings['training'];kind=c.get('model','cascade')
    kwargs=dict(real_only=c.get('real_only',False),train_folds=fold_spec(c.get('split_id',1))['train'])
    if kind=='segrefiner':return ProducerMixedSegRefiner(settings['producers'],rows,c['seed'],model_size=c['model_size'],pad_width=c['pad_width'],**kwargs)
    if kind!='cascade':raise ValueError('Unknown mixed model')
    return ProducerMixedCascade(settings['producers'],rows,c['seed'],**kwargs)


def assessment(root,model,c,epoch,output=None,writer=None):
    result={}
    for producer in PRODUCERS:
        result[producer]=evaluate_backend(model,real_dataset(root,'val',producer),c,epoch,
            writer=writer[producer] if writer else None,output=output/producer if output else None,
            record_path=root/f'training/validation_epochs/epoch_{epoch:02d}/{producer}.json',expected_fold=fold_spec(c.get('split_id',1))['val'][0])
    return result


def optimize_epoch(model,loader,opt,scaler,criterion,c,epoch,step):
    return original_optimize(c.get('model','cascade'),model,loader,opt,scaler,criterion,c,epoch,step)


def verify_training(root):
    root=Path(root)
    if not (root/'training/completion.json').exists():raise ValueError('Completed training required before final test')
    settings=verify_campaign(root);c=settings['training'];run=root/'training';verify_seal(run,root)
    result=read(run/'summary.json');history=read(run/'history.json')
    has_warm_start=c.get('warm_start') is not None
    expected_warm_sha=digest(c['warm_start']) if has_warm_start else None
    if (read(run/'config.json')!=c or result.get('loss','bce')!=c.get('loss','bce') or result['model']!=c.get('model','cascade')
            or result['test_evaluated'] or result['warm_start_verified'] is not has_warm_start
            or result['warm_start_sha256']!=expected_warm_sha
            or result.get('initialization','synthetic')!=c.get('initialization','synthetic')
            or not result.get('initialization_verified',has_warm_start)
            or result['best_checkpoint_sha256']!=digest(run/'best_model.pth')
            or [r['epoch'] for r in history]!=list(range(result['completed_epoch']+1))):
        raise ValueError('Training identity/history changed')
    best=selection_score(history[0]['validation']);best_epoch=0;wait=0
    for row in history:
        value=selection_score(row['validation'])
        if not np.isclose(value,row['score'],atol=1e-12,rtol=0):raise ValueError('Dual validation score changed')
        if row['epoch']:
            if value>best+c['min_delta']:best,best_epoch,wait=value,row['epoch'],0
            else:wait+=1
            verify_source_audit(read(run/f'source_epochs/epoch_{row["epoch"]:02d}.json'),read(root/'split_manifest.json')['train'],c['seed'],row['epoch'],real_only=c.get('real_only',False))
        if row['best_epoch']!=best_epoch:raise ValueError('Historical best epoch mismatch')
        ids={r['patch_id'] for r in read(root/'split_manifest.json')['val']}
        for producer in PRODUCERS:
            records=read(run/f'validation_epochs/epoch_{row["epoch"]:02d}/{producer}.json')
            if len(records)!=len(ids) or {r['patch_id'] for r in records}!=ids:
                raise ValueError('Validation diagnostic patch coverage mismatch')
            totals=row['validation'][producer]['preservation']
            if any(sum(r[k] for r in records)!=v for k,v in totals.items() if k!='harmful_edit_fraction'):
                raise ValueError('Validation per-patch transitions differ from aggregate history')
    expected_records={f'epoch_{epoch:02d}/{p}.json' for epoch in range(result['completed_epoch']+1) for p in PRODUCERS}
    if {str(p.relative_to(run/'validation_epochs')) for p in (run/'validation_epochs').rglob('*.json')}!=expected_records:
        raise ValueError('Incomplete epoch/producer validation diagnostics')
    expected={f'epoch_{epoch:02d}.json' for epoch in range(1,result['completed_epoch']+1)}
    if {p.name for p in (run/'source_epochs').glob('*.json')}!=expected:raise ValueError('Epoch audit coverage mismatch')
    if (result['best_epoch']!=best_epoch or not np.isclose(result['selection_score'],best,atol=1e-12,rtol=0)
            or not np.isclose(selection_score(result['validation']),best,atol=1e-12,rtol=0)
            or result['completed_epoch']>c['epochs'] or (result['completed_epoch']<c['epochs'] and wait<c['patience'])):
        raise ValueError('Selection/stopping does not follow both producers')
    return result


def train(root):
    root=Path(root);settings=verify_campaign(root);c=settings['training'];run=root/'training';run.mkdir(exist_ok=True)
    if (run/'completion.json').exists():return verify_training(root)
    if (run/'config.json').exists() and read(run/'config.json')!=c:raise ValueError('Training config changed')
    save_json(run/'config.json',c)
    model,criterion,opt,scheduler,scaler=components(c,c.get('model','cascade'))
    data=mixed_dataset(settings,read(root/'split_manifest.json')['train'])
    generator=torch.Generator().manual_seed(c['seed'])
    loader=DataLoader(data,batch_size=c['batch_size'],sampler=RandomSampler(data,generator=generator),num_workers=0,
        pin_memory=torch.device(c['device']).type=='cuda',generator=torch.Generator().manual_seed(c['seed']))
    latest=run/'last_checkpoint.pt';first,step,best_epoch,wait=1,0,0,0;best=-math.inf;history=[];best_state=None
    resumed=latest.exists()
    if resumed:
        saved=torch.load(latest,map_location='cpu',weights_only=False)
        if saved['config_sha256']!=digest(run/'config.json') or saved['source_sha256']!=digest(root/'source_provenance.json'):
            raise ValueError('Resume config/source changed')
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        restore_rng(saved['rng'],generator)
        first,step,history=saved['epoch']+1,saved['step'],saved['history']
        best,best_epoch,best_state,wait=saved['best_score'],saved['best_epoch'],saved['best_state'],saved['wait'];del saved
        save_checkpoint(run/'best_model.pth',best_state)
    def snapshot(epoch):
        save_checkpoint(latest,dict(epoch=epoch,step=step,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),rng=capture_rng(generator),history=history,best_score=best,best_epoch=best_epoch,best_state=best_state,wait=wait,
            config_sha256=digest(run/'config.json'),source_sha256=digest(root/'source_provenance.json')))
        save_json(run/'history.json',history)
    started=time.monotonic()
    writers={p:SummaryWriter(str(root/f'tensorboard/validation_{p}'),purge_step=first if resumed else None) for p in PRODUCERS}
    try:
        with SummaryWriter(str(root/'tensorboard/optimization'),purge_step=first if resumed else None) as writer:
            if not resumed:
                metric=assessment(root,model,c,0,writer=writers);best=selection_score(metric);scheduler.step(best)
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};save_checkpoint(run/'best_model.pth',best_state)
                history.append(dict(epoch=0,score=best,validation=metric,best_epoch=0));snapshot(0)
            for epoch in range(first,c['epochs']+1):
                if wait>=c['patience']:break
                print(f'MIXED PRODUCERS epoch={epoch}/{c["epochs"]} real={len(data.rows)*(5 if data.real_only else 4)} synthetic={0 if data.real_only else len(data.rows)}',flush=True)
                save_json(run/'progress.json',dict(phase='optimization',epoch=epoch,best_epoch=best_epoch,updated_at=time.time()))
                optimization,step=optimize_epoch(model,loader,opt,scaler,criterion,c,epoch,step)
                audit=source_audit(data);verify_source_audit(audit,data.rows,c['seed'],epoch,real_only=data.real_only)
                save_json(run/f'source_epochs/epoch_{epoch:02d}.json',audit)
                save_json(run/'progress.json',dict(phase='validation',epoch=epoch,best_epoch=best_epoch,updated_at=time.time()))
                metric=assessment(root,model,c,epoch,writer=writers);value=selection_score(metric)
                improved=value>best+c['min_delta'];wait=0 if improved else wait+1
                if improved:best,best_epoch,best_state=value,epoch,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                scheduler.step(value)
                history.append(dict(epoch=epoch,optimization=optimization,validation=metric,score=value,best_epoch=best_epoch,best_score=best,wait=wait,source_counts=audit['counts']))
                snapshot(epoch)
                if improved:save_checkpoint(run/'best_model.pth',best_state)
                writer.add_scalar('loss/online_epoch_mean',optimization['loss'],epoch);writer.add_scalar('selection/mean_geometry_both_producers',value,epoch)
                for key,count in audit['counts'].items():writer.add_scalar('sources/'+key,count,epoch)
                for j,group in enumerate(opt.param_groups):writer.add_scalar(f'optimizer/lr_group{j}',group['lr'],epoch)
                print(f'MIXED PRODUCERS RESULT epoch={epoch} score={value:.6f} best_epoch={best_epoch} wait={wait} sources={audit["counts"]}',flush=True)
            save_checkpoint(run/'last_model.pth',{k:v.detach().cpu() for k,v in model.state_dict().items()});model.load_state_dict(best_state)
            final=assessment(root,model,c,best_epoch,run/'validation_best')
    finally:
        for writer in writers.values():writer.close()
    if not np.isclose(selection_score(final),best,atol=1e-12,rtol=0):raise ValueError('Best checkpoint confirmation mismatch')
    result=dict(status='completed',model=c.get('model','cascade'),split_id=c.get('split_id',1),loss=c.get('loss','bce'),completed_epoch=history[-1]['epoch'],best_epoch=best_epoch,
        selection_score=best,selection_metric='mean_geometry_both_producers',validation=final,
        best_checkpoint_sha256=digest(run/'best_model.pth'),
        initialization=c.get('initialization','synthetic'),initialization_verified=True,
        warm_start_verified=c.get('warm_start') is not None,
        warm_start_sha256=digest(c['warm_start']) if c.get('warm_start') is not None else None,
        training_samples_per_epoch=len(data),test_evaluated=False,indirect_test_fold_dependency=True,independent_outer_test=False,
        seconds_this_execution=time.monotonic()-started)
    save_json(run/'summary.json',result)
    seal_outputs(run,root,extras=['summary.json','config.json','history.json','best_model.pth','last_model.pth','last_checkpoint.pt'],folders=['validation_best','validation_epochs','source_epochs'])
    save_json(run/'progress.json',dict(phase='trained',epoch=result['completed_epoch'],best_epoch=best_epoch,updated_at=time.time()))
    return result


def verify_test(root,producer):
    root=Path(root);training=verify_training(root);run=root/'test'/producer;verify_inputs(root,test=True);verify_seal(run,root)
    r=read(run/'summary.json')
    if (r['producer']!=producer or r['model']!=training['model'] or r['checkpoint_sha256']!=training['best_checkpoint_sha256']
            or r.get('initialization','synthetic')!=training.get('initialization','synthetic')
            or r['checkpoint_epoch']!=training['best_epoch'] or r['patches']!=len(read(root/'split_manifest.json')['test'])
            or r.get('independent_outer_test') is not False):raise ValueError('Final test identity changed')
    return r


def test(root,producer):
    if producer not in PRODUCERS:raise ValueError('Unknown producer')
    root=Path(root);training=verify_training(root);run=root/'test'/producer
    if (run/'completion.json').exists():return verify_test(root,producer)
    verify_inputs(root,test=True);c=read(root/'config.json')['training'];run.mkdir(parents=True,exist_ok=True)
    model,*_=components(c,c.get('model','cascade'));model.load_state_dict(torch.load(root/'training/best_model.pth',map_location='cpu',weights_only=True))
    data=real_dataset(root,'test',producer)
    test_fold=fold_spec(c.get('split_id',1))['test'][0]
    metrics=evaluate_backend(model,data,c,training['best_epoch'],output=run/'evaluation',expected_fold=test_fold)
    scores=score_full_validation(run,data,c,output_name='evaluation');scores.pop('selected_alpha',None)
    scores['selection']='Own confidence primary; producer confidence fixed auxiliary; no test selection'
    if not np.isclose(scores['variants']['0']['all']['ap50'],metrics['refined']['ap'],rtol=0,atol=1e-12):raise ValueError('AP mismatch')
    ids={r['patch_id'] for r in data.rows}
    for folder in ['masks','probabilities']:
        if {int(p.stem) for p in (run/'evaluation'/folder).glob('*.npy')}!=ids:raise ValueError('Test output coverage mismatch')
    for pid in ids:
        mask=np.load(run/f'evaluation/masks/{pid}.npy',allow_pickle=False);p=np.load(run/f'evaluation/probabilities/{pid}.npy',allow_pickle=False)
        if not np.array_equal(mask,p>=.5) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid test outputs')
    result=dict(status='completed',model=c.get('model','cascade'),producer=producer,split_id=c.get('split_id',1),evaluation_fold=test_fold,patches=len(data),checkpoint_epoch=training['best_epoch'],
        initialization=training.get('initialization','synthetic'),
        checkpoint_sha256=training['best_checkpoint_sha256'],metrics=metrics,score_comparison=scores,
        primary_ap50_own=metrics['refined']['ap'],auxiliary_ap50_producer=scores['variants']['1']['all']['ap50'],
        indirect_test_fold_dependency=True,independent_outer_test=False)
    save_json(run/'summary.json',result);seal_outputs(run,root,extras=['summary.json'],folders=['evaluation'])
    return result
