"""U-Net2D producers sharing the median HRNet data, targets and OOF metrics."""
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
import torch
from torch.utils.tensorboard import SummaryWriter

from parcel_hrnet.data import FOLDS,temporal_settings
from parcel_hrnet.metrics import BinaryMetrics
from parcel_hrnet.engine import (save_json,save_checkpoint,digest,masked_loss,make_loader,
                                datasets_for,export_prediction,visual_panel as hrnet_panel)
from .model import UNet2D


def make_model(settings):
    name=settings.get('model','unet2d')
    if name=='unet2d':return UNet2D(in_channels=10,num_classes=3,base_width=settings['base_width'])
    if name=='neurofuser_basic_cnn':
        from neurofixer.models.neurofuser_basic import build_neurofuser_basic_cnn
        return build_neurofuser_basic_cnn(in_channels=10,num_classes=3,latent_dim=settings['latent_dim'])
    if name=='neurofuser_basic_vit':
        from neurofixer.models.neurofuser_basic import build_neurofuser_basic_vit
        return build_neurofuser_basic_vit(in_channels=10,num_classes=3,latent_dim=settings['latent_dim'],patch_size=settings['patch_size'])
    raise ValueError('Unknown producer architecture: '+name)


def setup(settings):
    torch.set_num_threads(settings['cpu_threads']);torch.manual_seed(settings['seed'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(settings['seed'])
    np.random.seed(settings['seed']);random.seed(settings['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True


def panel(image,prediction,target,probabilities,mode,label='U-Net2D'):
    # The historical display already uses exactly the cached temporal image and
    # target palette. Relabel only its producer header; mathematical inputs stay identical.
    value=hrnet_panel(image,prediction,target,probabilities,mode)
    canvas=Image.fromarray(value.transpose(1,2,0));draw=ImageDraw.Draw(canvas);w=target.shape[1]
    draw.rectangle((2*w,0,3*w-1,23),fill=(24,24,24));draw.text((2*w+3,5),label+' 3 classes',fill='white')
    return np.asarray(canvas).transpose(2,0,1).copy()


def run_epoch(model,batches,settings,optimizer=None,writer=None,epoch=0,visuals=(),export=None):
    training=optimizer is not None;model.train(training);device=torch.device(settings.get('device','cuda'))
    meter=BinaryMetrics();loss_sum=0.;valid_count=0;cm=np.zeros((3,3),np.int64);records=[];start=time.monotonic()
    for step,batch in enumerate(batches,1):
        x=batch['image'].to(device,non_blocking=device.type=='cuda');target=batch['target'].to(device,non_blocking=device.type=='cuda')
        if training:optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training),torch.autocast(device.type,dtype=torch.bfloat16,enabled=settings['precision']=='bf16'):
            logits=model(x);loss,count=masked_loss(logits,target)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite U-Net2D loss')
        if training and count:loss.backward();optimizer.step()
        loss_sum+=float(loss.detach())*count;valid_count+=count
        predictions=logits.detach().argmax(1).cpu().numpy();probabilities=logits.detach().float().softmax(1).cpu().numpy()
        truths=batch['target'].cpu().numpy()
        for index,(pred,truth,probs) in enumerate(zip(predictions,truths,probabilities)):
            meter.update(pred,truth,probs[1]);valid=truth!=19
            cm+=np.bincount((3*truth[valid]+pred[valid]).ravel(),minlength=9).reshape(3,3)
            pid=int(batch['patch_id'][index]);geo=int(batch['geographic_fold'][index])
            if writer and pid in visuals:
                row=next(r for r in batches.dataset.rows if r['patch_id']==pid);raw,_=batches.dataset.raw(row)
                label={'neurofuser_basic_cnn':'NeuroFuser CNN','neurofuser_basic_vit':'NeuroFuser ViT'}.get(settings.get('model'),'U-Net2D')
                writer.add_image(f'predictions/patch_{pid}',panel(raw,pred,truth,probs,temporal_settings(settings),label),epoch)
            if export:
                export_prediction(export['output'],pid,geo,batch['timestamp'][index],pred,probs,export['provenance'],
                                  source_dates=json.loads(batch['source_dates'][index]))
                single=BinaryMetrics();single.update(pred,truth,probs[1]);records.append(dict(patch_id=pid,geographic_fold=geo,**single.compute()))
        if step%settings['log_every']==0 or step==len(batches):
            print(f'epoch={epoch} phase={"optimization" if training else "eval"} batch={step}/{len(batches)} loss={float(loss.detach()):.5f} elapsed={time.monotonic()-start:.1f}s',flush=True)
    metrics=meter.compute();metrics.update(loss=loss_sum/max(valid_count,1),seconds=time.monotonic()-start,confusion_matrix_3class=cm.tolist())
    if writer:
        writer.add_scalar('loss/loss',metrics['loss'],epoch)
        for key in ('iou','precision','recall','gtc','ap','ar'):
            if metrics[key] is not None:writer.add_scalar(f'metrics/{key}',metrics[key],epoch)
        writer.add_scalar('timing/epoch_seconds',metrics['seconds'],epoch)
        for k,name in enumerate(('background','parcel','margin')):
            union=cm[k].sum()+cm[:,k].sum()-cm[k,k]
            if union:writer.add_scalar(f'three_class_iou/{name}',cm[k,k]/union,epoch)
        writer.flush()
    return metrics,records


def capture_rng(generator):
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],loader=generator.get_state())


def restore_rng(state,generator):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if state['cuda']:torch.cuda.set_rng_state_all(state['cuda'])
    generator.set_state(state['loader'])


def train_fold(campaign,settings,fold):
    campaign=Path(campaign);setup(settings);run=campaign/'training'/f'fold_{fold}';run.mkdir(parents=True,exist_ok=True)
    datasets,manifest=datasets_for(campaign,settings,fold,settings.get('max_samples'))
    for name,value in (('split_manifest.json',manifest),('config.json',settings)):
        path=run/name
        if path.exists() and json.loads(path.read_text())!=value:raise ValueError('Split/normalization/configuration changed on resume')
        save_json(path,value)
    if (run/'summary.json').exists():
        summary=json.loads((run/'summary.json').read_text())
        if digest(run/'best_checkpoint.pt')!=summary['checkpoint_sha256']:raise ValueError('Completed U-Net checkpoint changed')
        return summary
    device=torch.device(settings.get('device','cuda'));model=make_model(settings).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=settings['learning_rate']);generator=torch.Generator().manual_seed(settings['seed'])
    first=1;best_score=-1.;best_epoch=0;best=None;history=[];global_step=0;latest=run/'last_checkpoint.pt'
    if latest.exists():
        state=torch.load(latest,map_location='cpu',weights_only=False)
        model.load_state_dict(state['state_dict']);optimizer.load_state_dict(state['optimizer'])
        first=state['epoch']+1;best_score=state['best_score'];best_epoch=state['best_epoch'];best=state['best_checkpoint']
        history=state['history'];global_step=state['global_step'];restore_rng(state['rng'],generator)
        save_checkpoint(run/'best_checkpoint.pt',best);save_json(run/'history.json',history);del state
    loaders=dict(optimization=make_loader(datasets['train'],settings,True,generator),
                 train=make_loader(datasets['train'],settings,False,torch.Generator()),
                 val=make_loader(datasets['val'],settings,False,torch.Generator()))
    tb=campaign/'tensorboard'/f'fold_{fold}';writers={s:SummaryWriter(str(tb/s),purge_step=first) for s in ('train','val','optimization')}
    visuals={s:np.random.default_rng(settings['seed']).permutation(d.patch_ids if hasattr(d,'patch_ids') else [r['patch_id'] for r in d.rows])[:settings['tensorboard_images']].tolist() for s,d in datasets.items()}
    try:
        for epoch in range(first,settings['epochs']+1):
            print(f'{settings.get("model","unet2d").upper()} FOLD {fold} EPOCH {epoch}/{settings["epochs"]}',flush=True)
            online,_=run_epoch(model,loaders['optimization'],settings,optimizer=optimizer,epoch=epoch)
            global_step+=len(loaders['optimization'])
            print(f'{settings.get("model","unet2d").upper()} FOLD {fold} EPOCH {epoch} fixed train evaluation',flush=True)
            train,_=run_epoch(model,loaders['train'],settings,writer=writers['train'],epoch=epoch,visuals=visuals['train'])
            val,_=run_epoch(model,loaders['val'],settings,writer=writers['val'],epoch=epoch,visuals=visuals['val'])
            if val['iou'] is None:raise ValueError('Validation has no valid pixels')
            improved=val['iou']>best_score
            if improved:
                best_score=val['iou'];best_epoch=epoch
                best=dict(model=settings.get('model','unet2d'),epoch=epoch,producer_fold=fold,settings=settings,validation_iou=best_score,
                          state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            history.append(dict(epoch=epoch,optimization=online,train=train,val=val))
            writers['optimization'].add_scalar('optimization/online_epoch_loss',online['loss'],epoch)
            writers['optimization'].add_scalar('optimization/learning_rate',optimizer.param_groups[0]['lr'],epoch);writers['optimization'].flush()
            save_checkpoint(latest,dict(epoch=epoch,state_dict=model.state_dict(),optimizer=optimizer.state_dict(),best_score=best_score,
                best_epoch=best_epoch,best_checkpoint=best,global_step=global_step,history=history,rng=capture_rng(generator)))
            if improved:save_checkpoint(run/'best_checkpoint.pt',best)
            save_json(run/'history.json',history)
            save_json(run/'progress.json',dict(epoch=epoch,best_epoch=best_epoch,best_validation_iou=best_score,
                optimization_seconds=online['seconds'],train_evaluation_seconds=train['seconds'],validation_seconds=val['seconds'],updated_at=time.time()))
            print(f'fold={fold} epoch={epoch} train_iou={train["iou"]:.4f} val_iou={val["iou"]:.4f} best_epoch={best_epoch}',flush=True)
    finally:
        for writer in writers.values():writer.close()
    summary=dict(fold=fold,model=settings.get('model','unet2d'),epochs=settings['epochs'],best_epoch=best_epoch,best_validation_iou=best_score,
                 checkpoint_sha256=digest(run/'best_checkpoint.pt'))
    save_json(run/'summary.json',summary)
    progress=json.loads((run/'progress.json').read_text()) if (run/'progress.json').exists() else {}
    progress.update(epoch=settings['epochs'],best_epoch=best_epoch,best_validation_iou=best_score,phase='trained',updated_at=time.time())
    save_json(run/'progress.json',progress)
    return summary


def evaluate_fold(campaign,settings,fold):
    campaign=Path(campaign);setup(settings);out=campaign/'test'/f'fold_{fold}';out.mkdir(parents=True,exist_ok=True)
    checkpoint=campaign/'training'/f'fold_{fold}'/'best_checkpoint.pt';sha=digest(checkpoint)
    if (out/'metrics.json').exists():
        if json.loads((out/'metrics.json').read_text())['checkpoint_sha256']!=sha:raise ValueError('Test checkpoint changed')
        return
    summary=json.loads((campaign/'training'/f'fold_{fold}'/'summary.json').read_text())
    if summary['epochs']!=settings['epochs'] or summary['checkpoint_sha256']!=sha:raise ValueError('Complete producer required before test')
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);model=make_model(settings).to(settings.get('device','cuda'));model.load_state_dict(state['state_dict'])
    datasets,manifest=datasets_for(campaign,settings,fold,settings.get('max_samples'));data=datasets['test']
    provenance=dict(model=settings.get('model','unet2d'),producer_fold=fold,folds=FOLDS[fold],epoch=state['epoch'],checkpoint_sha256=sha,
        temporal_mode=temporal_settings(settings),normalization=manifest['normalization'],source_provenance_sha256=digest(campaign/'source_provenance.json'))
    with SummaryWriter(str(campaign/'diagnostics/test'/f'fold_{fold}')) as writer:
        metrics,records=run_epoch(model,make_loader(data,settings,False,torch.Generator()),settings,writer=writer,epoch=state['epoch'],
            visuals=[r['patch_id'] for r in data.rows[:settings['tensorboard_images']]],
            export=dict(output=campaign/'coarse/official_out_of_fold',provenance=provenance))
    if records:
        with (out/'per_patch.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    save_json(out/'metrics.json',dict(fold=fold,model=settings.get('model','unet2d'),best_epoch=state['epoch'],metrics=metrics,checkpoint_sha256=sha))
