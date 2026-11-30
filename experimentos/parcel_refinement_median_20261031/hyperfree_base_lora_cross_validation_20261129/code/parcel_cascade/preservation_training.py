"""Frozen preservation trials with correction-retention constraints and full-state resume."""
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader,RandomSampler
from torch.utils.tensorboard import SummaryWriter

from parcel_hrnet.engine import digest,save_json,save_checkpoint
from parcel_mixed.campaign import read,input_paths,seal_outputs,verify_seal
from parcel_mixed.data import MixedCascade
from parcel_segrefiner.legacy_state import capture_rng,restore_rng
from parcel_segrefiner.agnostic import geometry_score
from .agnostic import setup,validate_splits
from .data import CascadeDataset
from .model import build_model
from .preservation import PreservationLoss,evaluate,eligible,rank,pick


def verify_campaign(root):
    root=Path(root);proof=read(root/'source_provenance.json')
    for name,sha in proof['files'].items():
        if digest(root/name)!=sha:raise ValueError('Frozen preservation source changed: '+name)
    s=read(root/'config.json');c=s['base_config'];splits=read(root/'split_manifest.json');validate_splits(splits)
    if (s.get('existing_oof_authorized') is not True or s.get('indirect_test_fold_dependency') is not True
            or s.get('independent_outer_test') is not False):raise ValueError('Explicit existing-OOF provenance required')
    if digest(c['initial_checkpoint'])!=proof['initial_sha256'] or digest(c['warm_start'])!=proof['warm_sha256']:
        raise ValueError('Initial/warm weights changed')
    cases=s['cases']
    if len({v['name'] for v in cases})!=len(cases) or not cases:raise ValueError('Unique preservation cases required')
    for case in cases:PreservationLoss(case['weight'],s['margin'])
    files=read(root/'input_provenance.json')['files']
    if set(files)!=input_paths(splits['train']+splits['val']):raise ValueError('Unexpected train/val inputs')
    for name,sha in files.items():
        if digest(Path(c['coarse_run'])/name)!=sha:raise ValueError('OOF input changed: '+name)
    return s


def case_config(root,name):
    settings=read(root/'config.json');case=next((v for v in settings['cases'] if v['name']==name),None)
    if case is None:raise ValueError('Unknown preservation case')
    return {**settings['base_config'],'preservation_weight':case['weight'],'preservation_margin':settings['margin']}


def components(c):
    setup(c);model=build_model(c['initial_checkpoint'],'10bands',c['device']);model.requires_grad_(True)
    warm=torch.load(c['warm_start'],map_location='cpu',weights_only=True);model.load_state_dict(warm,strict=True)
    if not all(torch.equal(v.detach().cpu(),warm[k]) for k,v in model.state_dict().items()):raise ValueError('Warm weights mismatch')
    del warm
    criterion=PreservationLoss(c.get('preservation_weight',0.),c.get('preservation_margin',.25)).to(c['device'])
    opt=torch.optim.Adam(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2,min_lr=1e-7)
    scaler=torch.amp.GradScaler('cuda',enabled=c['amp'] and torch.device(c['device']).type=='cuda',init_scale=1024.)
    setup(c);return model,criterion,opt,scheduler,scaler


def validation_data(root):
    c=read(root/'config.json')['base_config']
    return CascadeDataset(c['coarse_run'],read(root/'split_manifest.json')['val'],'10bands')


def baseline(root):
    settings=verify_campaign(root);run=root/'baseline';c=settings['base_config']
    if (run/'completion.json').exists():verify_seal(run,root);return read(run/'metrics.json')
    run.mkdir(exist_ok=True);model,loss,*_=components({**c,'preservation_weight':0.,'preservation_margin':settings['margin']})
    metrics=evaluate(model,validation_data(root),loss,c,output=run)
    if (root/'baseline_reference.json').exists():
        reference=read(root/'baseline_reference.json')
        for key in ['iou','boundary_iou','precision','recall','ap','ar']:
            if not np.isclose(metrics['refined'][key],reference['refined'][key],rtol=0,atol=1e-12):raise ValueError('Original baseline metric mismatch')
        for key in ['fixed_errors','introduced_errors','changed_valid_pixels']:
            if metrics['preservation'][key]!=reference['preservation'][key]:raise ValueError('Original baseline edit-count mismatch')
    save_json(run/'summary.json',dict(checkpoint_sha256=digest(c['warm_start']),metrics=metrics))
    seal_outputs(run,root,extras=['metrics.json','summary.json','per_patch.json'],folders=['masks','probabilities'])
    return metrics


def optimize_epoch(model,loader,opt,scaler,criterion,c,epoch,step):
    loader.dataset.set_epoch(epoch);model.train();device=next(model.parameters()).device
    totals={};examples=updates=skipped=0;started=time.monotonic()
    for i,batch in enumerate(loader):
        batch={k:v.to(device) for k,v in batch.items() if isinstance(v,torch.Tensor)}
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type,enabled=c['amp'] and device.type=='cuda'):outputs=model(batch['image'],batch['coarse_mask'])
        loss,parts=criterion(outputs,batch['target'],batch['valid_mask'],batch['coarse_mask'])
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite preservation train loss')
        if parts['valid_pixels']:
            scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),c['grad_clip'])
            if torch.isfinite(norm):updates+=1
            else:
                skipped+=1
                if not scaler.is_enabled():raise FloatingPointError('Nonfinite gradients')
            scaler.step(opt);scaler.update()
        n=batch['image'].shape[0];examples+=n;step+=1
        for k in ['loss','base_bce','preservation_penalty']:totals[k]=totals.get(k,0.)+parts[k]*n
        if (i+1)%50==0 or i+1==len(loader):print(f'PRESERVE TRAIN epoch={epoch} batch={i+1}/{len(loader)} loss={parts["loss"]:.5f} seconds={time.monotonic()-started:.1f}',flush=True)
    if not updates:raise ValueError('No finite optimization updates')
    return dict(**{k:v/examples for k,v in totals.items()},updates=updates,skipped_steps=skipped,seconds=time.monotonic()-started),step


def verify_case(root,name):
    settings=verify_campaign(root);run=root/'trials'/name
    if not (run/'completion.json').exists():raise ValueError('Completed preservation trial required')
    verify_seal(run,root);verify_seal(root/'baseline',root)
    result=read(run/'summary.json');c=case_config(root,name);history=read(run/'history.json');base=read(root/'baseline/metrics.json')
    if (read(run/'config.json')!=c or result['case']!=name or result['checkpoint_sha256']!=digest(run/'best_model.pth')
            or [v['epoch'] for v in history]!=list(range(result['completed_epoch']+1))):raise ValueError('Trial identity/config/history changed')
    best=rank(history[0]['validation'],base,settings['retention'],0);best_epoch=wait=0
    for row in history[1:]:
        value=rank(row['validation'],base,settings['retention'],row['epoch'])
        if value is not None and value>best:best,best_epoch,wait=value,row['epoch'],0
        else:wait+=1
    if (best_epoch!=result['best_epoch'] or rank(result['validation'],base,settings['retention'],best_epoch)!=best
            or result['completed_epoch']>c['epochs'] or (result['completed_epoch']<c['epochs'] and wait<c['patience'])):
        raise ValueError('Trial selection/stopping mismatch')
    ids={v['patch_id'] for v in read(root/'split_manifest.json')['train']}
    expected={f'epoch_{epoch:02d}.json' for epoch in range(1,result['completed_epoch']+1)}
    if {p.name for p in (run/'synthetic_epochs').glob('*.json')}!=expected:raise ValueError('Synthetic audit epoch set incomplete')
    val_ids={v['patch_id'] for v in read(root/'split_manifest.json')['val']}
    for epoch in range(result['completed_epoch']+1):
        records=read(run/f'epochs/epoch_{epoch:02d}/per_patch.json')
        if len(records)!=len(val_ids) or {v['patch_id'] for v in records}!=val_ids:raise ValueError('Validation transition audit incomplete')
        metrics=read(run/f'epochs/epoch_{epoch:02d}/metrics.json')
        for side in ['coarse','refined']:
            required={'tp','fp','fn','iou','boundary_iou','ap','ar'}
            if any(not required<=record.get(side,{}).keys() for record in records):raise ValueError('Per-patch paired metrics incomplete')
            for key in ['tp','fp','fn']:
                if sum(r[side][key] for r in records)!=metrics[side][key]:raise ValueError('Per-patch counts differ from pooled metrics')
        if epoch:
            records=read(run/f'synthetic_epochs/epoch_{epoch:02d}.json')['records']
            if len(records)!=len(ids) or {v['patch_id'] for v in records}!=ids or any(v['epoch']!=epoch for v in records):
                raise ValueError('Synthetic audit coverage mismatch')
    return result


def train_case(root,name):
    root=Path(root);settings=verify_campaign(root);base=baseline(root);c=case_config(root,name);run=root/'trials'/name
    run.mkdir(parents=True,exist_ok=True)
    if (run/'completion.json').exists():return verify_case(root,name)
    if (run/'config.json').exists() and read(run/'config.json')!=c:raise ValueError('Trial config changed')
    save_json(run/'config.json',c);model,loss,opt,scheduler,scaler=components(c)
    rows=read(root/'split_manifest.json')['train'];train=MixedCascade(c['coarse_run'],rows,c['seed']);val=validation_data(root)
    generator=torch.Generator().manual_seed(c['seed'])
    loader=DataLoader(train,batch_size=c['batch_size'],sampler=RandomSampler(train,generator=generator),num_workers=0,
                      pin_memory=torch.device(c['device']).type=='cuda',generator=torch.Generator().manual_seed(c['seed']))
    latest=run/'last_checkpoint.pt';first=1;step=0;history=[];best_epoch=wait=0;best=None;best_state=None
    if latest.exists():
        saved=torch.load(latest,map_location='cpu',weights_only=False)
        if saved['source_sha256']!=digest(root/'source_provenance.json') or saved['config_sha256']!=digest(run/'config.json'):raise ValueError('Resume source/config changed')
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        restore_rng(saved['rng'],generator);first=saved['epoch']+1;step=saved['step'];history=saved['history']
        best_epoch,wait,best_state=saved['best_epoch'],saved['wait'],saved['best_state'];best=tuple(saved['best_rank']);del saved
        save_checkpoint(run/'best_model.pth',best_state)
    def snapshot(epoch):
        save_checkpoint(latest,dict(epoch=epoch,step=step,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
            rng=capture_rng(generator),history=history,best_epoch=best_epoch,wait=wait,best_state=best_state,best_rank=best,
            source_sha256=digest(root/'source_provenance.json'),config_sha256=digest(run/'config.json')))
        save_json(run/'history.json',history)
    started=time.monotonic()
    with SummaryWriter(str(root/f'tensorboard/{name}/validation'),purge_step=first if latest.exists() else None) as vw, \
         SummaryWriter(str(root/f'tensorboard/{name}/optimization'),purge_step=first if latest.exists() else None) as ow:
        def assess(epoch):
            m=evaluate(model,val,loss,c,epoch,vw,record_path=run/f'epochs/epoch_{epoch:02d}/per_patch.json')
            save_json(run/f'epochs/epoch_{epoch:02d}/metrics.json',m);return m
        if not latest.exists():
            m=assess(0)
            for key in ['fixed_errors','introduced_errors','changed_valid_pixels']:
                if m['preservation'][key]!=base['preservation'][key]:raise ValueError('Cases must share the same starting masks')
            best=rank(m,base,settings['retention'],0)
            if best is None:raise ValueError('Warm start must be eligible')
            scheduler.step(geometry_score(m));best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            history.append(dict(epoch=0,validation=m,eligible=True,best_epoch=0));save_checkpoint(run/'best_model.pth',best_state);snapshot(0)
        for epoch in range(first,c['epochs']+1):
            if wait>=c['patience']:break
            print(f'PRESERVATION {name} lambda={c["preservation_weight"]} epoch={epoch}/{c["epochs"]}',flush=True)
            optimization,step=optimize_epoch(model,loader,opt,scaler,loss,c,epoch,step)
            if set(train.synthetic_records)!={r['patch_id'] for r in rows}:raise ValueError('Synthetic sample coverage incomplete')
            records=[train.synthetic_records[pid] for pid in sorted(train.synthetic_records)]
            save_json(run/f'synthetic_epochs/epoch_{epoch:02d}.json',dict(records=records,mean_iou=float(np.mean([r['iou'] for r in records]))))
            m=assess(epoch);score=rank(m,base,settings['retention'],epoch);improved=score is not None and score>best;wait=0 if improved else wait+1
            if improved:best,best_epoch=score,epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            scheduler.step(geometry_score(m))
            for key in ['loss','base_bce','preservation_penalty']:ow.add_scalar('loss/'+key,optimization[key],epoch)
            ow.add_scalar('optimizer/learning_rate',opt.param_groups[0]['lr'],epoch)
            history.append(dict(epoch=epoch,optimization=optimization,validation=m,eligible=score is not None,best_epoch=best_epoch,wait=wait))
            snapshot(epoch)
            if improved:save_checkpoint(run/'best_model.pth',best_state)
            save_json(run/'progress.json',dict(phase='training',epoch=epoch,best_epoch=best_epoch,wait=wait,eligible=score is not None,
                fixed=m['preservation']['fixed_errors'],new_errors=m['preservation']['introduced_errors'],updated_at=time.time()))
        save_checkpoint(run/'last_model.pth',{k:v.detach().cpu() for k,v in model.state_dict().items()});model.load_state_dict(best_state)
        final=evaluate(model,val,loss,c,best_epoch,output=run/'validation_best')
    if rank(final,base,settings['retention'],best_epoch)!=best:raise ValueError('Selected preservation output confirmation mismatch')
    result=dict(case=name,weight=c['preservation_weight'],completed_epoch=history[-1]['epoch'],best_epoch=best_epoch,validation=final,
        checkpoint_sha256=digest(run/'best_model.pth'),test_evaluated=False,training_samples_per_epoch=len(train),seconds_this_execution=time.monotonic()-started)
    save_json(run/'summary.json',result)
    seal_outputs(run,root,extras=['config.json','summary.json','history.json','best_model.pth','last_model.pth','last_checkpoint.pt'],folders=['epochs','synthetic_epochs','validation_best'])
    return result


def select(root):
    settings=verify_campaign(root)
    if not all((root/f'trials/{c["name"]}/completion.json').exists() for c in settings['cases']):
        raise ValueError('All trials must complete before selection/test')
    summaries={c['name']:verify_case(root,c['name']) for c in settings['cases']};base=baseline(root)
    selected=pick([dict(name=name,epoch=v['best_epoch'],metrics=v['validation']) for name,v in summaries.items()],base,settings['retention'])
    path=Path(settings['base_config']['warm_start']) if selected['name']=='baseline' else root/f'trials/{selected["name"]}/best_model.pth'
    result={**selected,'checkpoint':str(path),'checkpoint_sha256':digest(path),'improved':selected['name']!='baseline',
            'validation_only':True,'retention_minimum':settings['retention']}
    run=root/'selection';run.mkdir(exist_ok=True)
    if (run/'completion.json').exists():
        verify_seal(run,root)
        if read(run/'result.json')!=result:raise ValueError('Validation-selected result changed')
        return result
    save_json(run/'result.json',result);seal_outputs(run,root,extras=['result.json']);return result
