"""Full RGB/ten-band three-class training, AP/AR selection and guarded test."""
from pathlib import Path
import json
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader,RandomSampler
from torch.utils.tensorboard import SummaryWriter
from parcel_hrnet.engine import digest,save_json,save_checkpoint
from parcel_segrefiner.legacy_state import capture_rng,restore_rng
from scripts.cascade_loss_reselection import ap_ar_score
from scripts.checkpoint_selection import choose_epoch
from .engine import train_epoch
from .three_class_model import build_three_class_model
from .three_class_data import ThreeClassDataset
from .three_class_loss import ThreeClassGDLLoss
from .three_class_evaluation import evaluate


def configure(c):
    torch.set_num_threads(c['cpu_threads']);random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def dataset(root,config,mode,key,augment=False):
    rows=json.loads((root/'split_manifest.json').read_text())[key]
    allowed={'train':(1,2,3),'val_full':(4,),'test':(5,)}[key]
    if not rows or any(r['fold'] not in allowed for r in rows):raise ValueError('Invalid geographic cohort')
    c=config['training']
    return ThreeClassDataset(config['coarse_run'],rows,mode,augment,c['photometric'],c['seed'])


def audit_outputs(output,patch_ids):
    output=Path(output);expected=set(patch_ids)
    for name in ('classes','probabilities','masks','crop_probabilities','metadata'):
        suffix='json' if name=='metadata' else 'npy'
        if {int(p.stem) for p in (output/name).glob('*.'+suffix)}!=expected:raise ValueError('Missing three-class export: '+name)
    for pid in expected:
        meta=json.loads((output/'metadata'/f'{pid}.json').read_text())
        for name,value in meta['files_sha256'].items():
            if digest(output/name/f'{pid}.npy')!=value:raise ValueError('Three-class export hash changed')
        classes=np.load(output/'classes'/f'{pid}.npy');p=np.load(output/'probabilities'/f'{pid}.npy')
        mask=np.load(output/'masks'/f'{pid}.npy');crop=np.load(output/'crop_probabilities'/f'{pid}.npy')
        if p.shape!=(3,*classes.shape) or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not np.allclose(p.sum(0),1,atol=2e-5):
            raise ValueError('Invalid exported softmax')
        if not np.array_equal(classes,p.argmax(0)) or not np.array_equal(mask,classes==1) or not np.array_equal(crop,p[1]):
            raise ValueError('Categorical collapse/export mismatch')


def selected_training_summary(root,mode):
    root=Path(root);run=root/'full'/mode
    selected=json.loads((run/'training_summary.json').read_text())
    config=json.loads((root/'config.json').read_text());history=json.loads((run/'history.json').read_text())
    if digest(run/'history.json')!=selected['history_sha256'] or history[-1]['epoch']!=selected['completed_epoch']:
        raise ValueError('Selected training history changed')
    if choose_epoch(history,config['training']['min_delta'])['epoch']!=selected['best_epoch']:
        raise ValueError('Selected epoch does not match validation AP/AR')
    if digest(run/'best_model.pth')!=selected['checkpoint_sha256'] or digest(root/'source_provenance.json')!=selected['source_provenance_sha256']:
        raise ValueError('Checkpoint or source changed after selection')
    if digest(run/'validation_full/metrics.json')!=selected['validation_metrics_sha256']:
        raise ValueError('Validation selection changed')
    return selected


def train(root,mode):
    root=Path(root);config=json.loads((root/'config.json').read_text());c=config['training']
    run=root/'full'/mode;run.mkdir(parents=True,exist_ok=True)
    complete=run/'training_summary.json'
    if complete.exists():
        return selected_training_summary(root,mode)
    configure(c);device=torch.device(c['device'])
    model=build_three_class_model(config['initial_checkpoint'],mode,device)
    # Reset after parameter expansion, so paired runs share augmentation RNG.
    random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed'])
    optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=c['milestones'],gamma=.1)
    scaler=torch.amp.GradScaler('cuda',enabled=c['amp'] and device.type=='cuda',init_scale=1024.)
    criterion=ThreeClassGDLLoss().to(device);generator=torch.Generator().manual_seed(c['seed'])
    ds=dataset(root,config,mode,'train',True);validation=dataset(root,config,mode,'val_full')
    loader=DataLoader(ds,batch_size=c['batch_size'],sampler=RandomSampler(ds,generator=generator),num_workers=0,
                      pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(c['seed']))
    history=[];best_state=None;best_epoch=0;best_score=-float('inf');wait=0;step=0;first=1
    latest=run/'last_checkpoint.pt'
    if latest.exists():
        saved=torch.load(latest,map_location='cpu',weights_only=False)
        model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        restore_rng(saved['rng'],generator);history=saved['history'];best_state=saved['best_state'];best_epoch=saved['best_epoch'];best_score=saved['best_score']
        wait=saved['wait'];step=saved['step'];first=saved['epoch']+1;save_checkpoint(run/'best_model.pth',best_state);del saved
    tb=root/'tensorboard'/mode
    def snapshot(epoch):
        save_checkpoint(latest,dict(epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
            rng=capture_rng(generator),history=history,best_state=best_state,best_epoch=best_epoch,best_score=best_score,wait=wait,step=step))
        save_json(run/'history.json',history)
    start=time.monotonic()
    with SummaryWriter(str(tb/'train_batches'),purge_step=step+1 if latest.exists() else None) as writer, SummaryWriter(str(tb/'val'),purge_step=first if latest.exists() else None) as val_writer:
        if not latest.exists():
            baseline=evaluate(model,validation,criterion,c,val_writer,0);best_score=ap_ar_score(baseline)
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};save_checkpoint(run/'best_model.pth',best_state)
            history.append(dict(epoch=0,validation=baseline,best_score=best_score,best_epoch=0));snapshot(0)
        for epoch in range(first,c['epochs']+1):
            if wait>=c['patience']:break
            print(f'THREECLASS {mode} epoch={epoch}/{c["epochs"]} best={best_epoch} wait={wait}',flush=True)
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
            optimization,step=train_epoch(model,loader,optimizer,scaler,criterion,c,writer,step)
            metrics=evaluate(model,validation,criterion,c,val_writer,epoch);score=ap_ar_score(metrics)
            improved=score>best_score+c['min_delta'];wait=0 if improved else wait+1
            if improved:
                best_score=score;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            scheduler.step()
            writer.add_scalar('optimizer/learning_rate',optimizer.param_groups[0]['lr'],step)
            if device.type=='cuda':writer.add_scalar('gpu/peak_memory_gib',torch.cuda.max_memory_allocated()/2**30,step)
            history.append(dict(epoch=epoch,optimization=optimization,validation=metrics,best_score=best_score,best_epoch=best_epoch,wait=wait))
            snapshot(epoch)
            if improved:save_checkpoint(run/'best_model.pth',best_state)
            save_json(run/'progress.json',dict(phase='training',epoch=epoch,best_epoch=best_epoch,best_score=best_score,wait=wait,updated_at=time.time()))
        model.load_state_dict(best_state,strict=True)
        with SummaryWriter(str(tb/'validation_selected')) as selected_writer:
            selected=evaluate(model,validation,criterion,c,selected_writer,best_epoch,run/'validation_full')
        audit_outputs(run/'validation_full',validation.patch_ids)
        result=dict(input=mode,loss='gdl_three_class',classes=['background','crop','margin'],full_training=True,
             completed_epoch=history[-1]['epoch'],best_epoch=best_epoch,best_score=best_score,validation=selected,
             checkpoint_sha256=digest(run/'best_model.pth'),source_provenance_sha256=digest(root/'source_provenance.json'),
             history_sha256=digest(run/'history.json'),
             validation_metrics_sha256=digest(run/'validation_full/metrics.json'),test_evaluated=False,seconds_this_execution=time.monotonic()-start)
        save_json(complete,result);save_json(run/'progress.json',dict(phase='trained',best_epoch=best_epoch,updated_at=time.time()))
        return result


def test(root,mode):
    root=Path(root);run=root/'full'/mode
    if not (run/'training_summary.json').exists():raise ValueError('Full training and validation selection must finish before test')
    selected=selected_training_summary(root,mode)
    if not selected['full_training'] or selected['test_evaluated']:raise ValueError('Invalid training selection record')
    if digest(run/'best_model.pth')!=selected['checkpoint_sha256'] or digest(root/'source_provenance.json')!=selected['source_provenance_sha256']:
        raise ValueError('Checkpoint or source changed after selection')
    if digest(run/'validation_full/metrics.json')!=selected['validation_metrics_sha256']:raise ValueError('Validation selection changed')
    config=json.loads((root/'config.json').read_text());c=config['training']
    for name,value in json.loads((root/'test_input_provenance.json').read_text())['files'].items():
        if digest(Path(config['coarse_run'])/name)!=value:raise ValueError('Test input changed: '+name)
    data=dataset(root,config,mode,'test');output=run/'test'
    if (output/'provenance_audit.json').exists():
        audit=json.loads((output/'provenance_audit.json').read_text())
        if not audit['valid'] or audit['checkpoint_sha256']!=selected['checkpoint_sha256'] or audit['report_sha256']!=digest(output/'report.json') or audit['metrics_sha256']!=digest(output/'metrics.json'):
            raise ValueError('Cached test audit changed')
        audit_outputs(output,data.patch_ids);return json.loads((output/'report.json').read_text())
    configure(c);model=build_three_class_model(config['initial_checkpoint'],mode,c['device'])
    model.load_state_dict(torch.load(run/'best_model.pth',map_location='cpu',weights_only=True),strict=True)
    criterion=ThreeClassGDLLoss().to(c['device'])
    with SummaryWriter(str(root/'tensorboard'/mode/'test')) as writer:
        metrics=evaluate(model,data,criterion,c,writer,selected['best_epoch'],output)
    audit_outputs(output,data.patch_ids)
    result=dict(input=mode,metrics=metrics,best_epoch=selected['best_epoch'],checkpoint_sha256=selected['checkpoint_sha256'],
                source_provenance_sha256=selected['source_provenance_sha256'],completed_at=time.time())
    save_json(output/'report.json',result)
    save_json(output/'provenance_audit.json',dict(valid=True,patches=len(data),checkpoint_sha256=selected['checkpoint_sha256'],
             report_sha256=digest(output/'report.json'),metrics_sha256=digest(output/'metrics.json')))
    return result
