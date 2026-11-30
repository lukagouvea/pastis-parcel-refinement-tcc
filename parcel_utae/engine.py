"""Resumable temporal training with valid-pixel-weighted gradient accumulation."""
import csv
import itertools
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
import torch
from torch.utils.tensorboard import SummaryWriter

from parcel_hrnet.data import FOLDS
from parcel_hrnet.metrics import BinaryMetrics
from parcel_hrnet.engine import save_json,save_checkpoint,save_array,digest
from parcel_unet2d.engine import setup,capture_rng,restore_rng
from .data import read,datasets_for,make_loader,verify_sequences
from .model import build_model


class Meter:
    def __init__(self):self.binary=BinaryMetrics();self.inter=self.union=0
    def update(self,pred,target,prob):
        self.binary.update(pred,target,prob);valid=target!=19
        def band(mask):
            edge=mask&~ndimage.binary_erosion(mask,structure=np.ones((3,3)));edge&=valid
            return ndimage.binary_dilation(edge,structure=np.ones((3,3)),iterations=2)&valid
        a,b=band((pred==1)&valid),band((target==1)&valid)
        self.inter+=int((a&b).sum());self.union+=int((a|b).sum())
    def compute(self):return dict(**self.binary.compute(),boundary_iou=self.inter/max(self.union,1))


def export_prediction(root,pid,geo,dates,pred,prob,provenance,row):
    if geo not in provenance['folds']['test'] or geo in provenance['folds']['train']+provenance['folds']['val']:raise ValueError('Only held-out exports allowed')
    if dates!=row['dates']:raise ValueError('Temporal dates changed')
    base=Path(root)/'coarse/official_out_of_fold'
    for kind,value in [('masks',(pred==1).astype(np.uint8)),('classes',pred.astype(np.uint8)),('probabilities',prob.astype(np.float32))]:save_array(base/kind/f'{pid}.npy',value)
    save_json(base/f'metadata/{pid}.json',dict(**provenance,patch_id=pid,geographic_fold=geo,temporal_mode='series',timestamp='full_series',timestamp_index=None,
        timestamp_count=len(dates),source_dates=dates,raw_sha256=row['raw_sha256'],target_sha256=row['target_sha256'],temporal_shape=row['shape'],
        classes=dict(background=0,parcel=1,margin=2),void=19,binary_rule='argmax of3classes ==1; margin becomes background',
        artifacts_sha256={k:digest(base/k/f'{pid}.npy') for k in ['masks','classes','probabilities']}))


def run_epoch(model,loader,c,optimizer=None,writer=None,epoch=0,export=None):
    training=optimizer is not None;model.train(training);device=torch.device(c['device']);meter=Meter()
    iterator=iter(loader);accum=c['accumulation_steps'] if training else 1;loss_sum=valid_count=updates=step=0;start=time.monotonic();records=[]
    while True:
        group=list(itertools.islice(iterator,accum))
        if not group:break
        denominator=sum(int((b['target']!=19).sum()) for b in group)
        if training:optimizer.zero_grad(set_to_none=True)
        for batch in group:
            x=batch['image'].to(device,non_blocking=device.type=='cuda');positions=batch['positions'].to(device,non_blocking=device.type=='cuda')
            target=batch['target'].to(device,non_blocking=device.type=='cuda');count=int((batch['target']!=19).sum())
            with torch.set_grad_enabled(training),torch.autocast(device.type,dtype=torch.bfloat16,enabled=c['precision']=='bf16'):
                logits=model(x,batch_positions=positions)
                total=torch.nn.functional.cross_entropy(logits.float(),target,ignore_index=19,reduction='sum')
            if not torch.isfinite(total):raise FloatingPointError('Nonfinite UTAE loss')
            if training and denominator and count:(total/denominator).backward()
            loss_sum+=float(total.detach());valid_count+=count
            predictions=logits.detach().argmax(1).cpu().numpy();probabilities=logits.detach().float().softmax(1).cpu().numpy()
            if not np.isfinite(probabilities).all():raise FloatingPointError('Nonfinite UTAE probabilities')
            for i,(pred,truth,prob) in enumerate(zip(predictions,batch['target'].numpy(),probabilities)):
                meter.update(pred,truth,prob[1])
                if export is not None:
                    pid=int(batch['patch_id'][i]);geo=int(batch['geographic_fold'][i])
                    export_prediction(export['root'],pid,geo,__import__('json').loads(batch['source_dates'][i]),pred,prob,export['provenance'],export['rows'][pid])
                    one=Meter();one.update(pred,truth,prob[1]);records.append(dict(patch_id=pid,geographic_fold=geo,**one.compute()))
            step+=1
            if step%c['log_every']==0 or step==len(loader):print(f'UTAE epoch={epoch} phase={"optimization" if training else "evaluation"} batch={step}/{len(loader)} loss={float(total.detach())/max(count,1):.5f} elapsed={time.monotonic()-start:.1f}s',flush=True)
            del x,positions,target,logits,total
        if training and denominator:
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Nonfinite UTAE gradients')
            optimizer.step();updates+=1
    metrics=meter.compute();metrics.update(loss=loss_sum/max(valid_count,1),seconds=time.monotonic()-start,optimizer_updates=updates)
    if writer:
        writer.add_scalar('loss/loss',metrics['loss'],epoch)
        for key in ['iou','boundary_iou','precision','recall','ap','ar']:
            if metrics[key] is not None:writer.add_scalar('metrics/'+key,metrics[key],epoch)
        writer.add_scalar('timing/seconds',metrics['seconds'],epoch);writer.flush()
    return metrics,records


def identities(root):return dict(config_sha256=digest(root/'config.json'),source_sha256=digest(root/'source_provenance.json'),temporal_sha256=digest(root/'temporal_inputs/manifest.json'))


def train_fold(root,c,split):
    root=Path(root);setup(c);run=root/f'training/fold_{split}';run.mkdir(parents=True,exist_ok=True)
    verify_sequences(root,c)
    data,manifest=datasets_for(root,c,split)
    for name,value in [('config.json',c),('split_manifest.json',manifest)]:
        p=run/name
        if p.exists() and read(p)!=value:raise ValueError('Training configuration or split normalization changed')
        save_json(p,value)
    if (run/'summary.json').exists():
        summary=read(run/'summary.json')
        if digest(run/'best_checkpoint.pt')!=summary['checkpoint_sha256']:raise ValueError('Completed weights changed')
        return summary
    model=build_model(c).to(c['device']);optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate']);generator=torch.Generator().manual_seed(c['seed'])
    first=1;history=[];best=None;best_score=-1.;best_epoch=0;latest=run/'last_checkpoint.pt';ids=identities(root)
    if latest.exists():
        saved=torch.load(latest,map_location='cpu',weights_only=False)
        if any(saved[k]!=v for k,v in ids.items()):raise ValueError('Resume source/config/temporal inventory changed')
        model.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer']);restore_rng(saved['rng'],generator)
        first=saved['epoch']+1;history=saved['history'];best=saved['best_checkpoint'];best_score=saved['best_score'];best_epoch=saved['best_epoch']
        save_checkpoint(run/'best_checkpoint.pt',best);save_json(run/'history.json',history);del saved
    loaders=dict(optimization=make_loader(data['train'],c,True,generator),val=make_loader(data['val'],c,False,torch.Generator()))
    writers={s:SummaryWriter(str(root/f'tensorboard/fold_{split}/{s}'),purge_step=first) for s in ['optimization','val']}
    try:
        for epoch in range(first,c['epochs']+1):
            print(f'UTAE SPLIT={split} EPOCH={epoch}/{c["epochs"]} ALL_DATES microbatch={c["batch_size"]} accumulation={c["accumulation_steps"]}',flush=True)
            save_json(run/'progress.json',dict(phase='optimization',epoch=epoch,best_epoch=best_epoch,updated_at=time.time()))
            optimization,_=run_epoch(model,loaders['optimization'],c,optimizer=optimizer,writer=writers['optimization'],epoch=epoch)
            save_json(run/'progress.json',dict(phase='validation',epoch=epoch,best_epoch=best_epoch,updated_at=time.time()))
            validation,_=run_epoch(model,loaders['val'],c,writer=writers['val'],epoch=epoch)
            if validation['iou'] is None:raise ValueError('No valid validation pixels')
            improved=validation['iou']>best_score
            if improved:
                best_score=validation['iou'];best_epoch=epoch
                best=dict(model='utae_parcel',producer_fold=split,epoch=epoch,settings=c,validation_iou=best_score,
                    state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            history.append(dict(epoch=epoch,optimization=optimization,val=validation))
            save_checkpoint(latest,dict(epoch=epoch,state_dict=model.state_dict(),optimizer=optimizer.state_dict(),history=history,
                best_checkpoint=best,best_score=best_score,best_epoch=best_epoch,rng=capture_rng(generator),**ids))
            if improved:save_checkpoint(run/'best_checkpoint.pt',best)
            save_json(run/'history.json',history)
            save_json(run/'progress.json',dict(phase='epoch_complete',epoch=epoch,best_epoch=best_epoch,best_validation_iou=best_score,
                optimization_seconds=optimization['seconds'],validation_seconds=validation['seconds'],updated_at=time.time()))
            print(f'UTAE RESULT split={split} epoch={epoch} val_iou={validation["iou"]:.6f} best_epoch={best_epoch}',flush=True)
    finally:
        for writer in writers.values():writer.close()
    summary=dict(model='utae_parcel',fold=split,epochs=c['epochs'],best_epoch=best_epoch,best_validation_iou=best_score,
        checkpoint_sha256=digest(run/'best_checkpoint.pt'),temporal_manifest_sha256=ids['temporal_sha256'],training_evaluation='Online optimization only; no extra full train inference')
    save_json(run/'summary.json',summary);return summary


def evaluate_fold(root,c,split):
    root=Path(root);setup(c);run=root/f'test/fold_{split}';run.mkdir(parents=True,exist_ok=True)
    verify_sequences(root,c)
    checkpoint=root/f'training/fold_{split}/best_checkpoint.pt';sha=digest(checkpoint);summary=read(root/f'training/fold_{split}/summary.json')
    if summary['epochs']!=c['epochs'] or summary['checkpoint_sha256']!=sha:raise ValueError('Complete unchanged training required before test')
    if (run/'metrics.json').exists():
        if read(run/'metrics.json')['checkpoint_sha256']!=sha:raise ValueError('Test weights changed')
        return
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False);model=build_model(c).to(c['device']);model.load_state_dict(saved['state_dict'])
    data,manifest=datasets_for(root,c,split)
    provenance=dict(model='utae_parcel',producer_fold=split,folds=FOLDS[split],epoch=saved['epoch'],checkpoint_sha256=sha,
        normalization=manifest['normalization'],temporal_manifest_sha256=digest(root/'temporal_inputs/manifest.json'),source_provenance_sha256=digest(root/'source_provenance.json'),
        reference_date=c['reference_date'],refiner_display_temporal_mode='median')
    metrics,records=run_epoch(model,make_loader(data['test'],c,False,torch.Generator()),c,epoch=saved['epoch'],
        export=dict(root=root,provenance=provenance,rows={r['patch_id']:r for r in data['test'].rows}))
    if records:
        with (run/'per_patch.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    save_json(run/'metrics.json',dict(model='utae_parcel',fold=split,test_fold=FOLDS[split]['test'][0],best_epoch=saved['epoch'],checkpoint_sha256=sha,metrics=metrics))
