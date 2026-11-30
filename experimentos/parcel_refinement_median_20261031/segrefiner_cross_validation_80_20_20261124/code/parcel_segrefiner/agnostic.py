"""Synthetic-only training/selection, with fixed held-out corruption bank."""
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader,RandomSampler,Dataset
from torch.utils.tensorboard import SummaryWriter

from parcel_hrnet.engine import digest,save_json,save_array,save_checkpoint
from .curriculum import SyntheticCoarseDataset,synthetic_sample
from .data import SegRefinerDataset,crop_triplet
from .legacy_optimization import build_optimizer,configure_stage,DenoisingLoss
from .legacy_state import capture_rng,restore_rng
from .model import SegRefinerLR
from .pilot import probe
from .spectral import spectral_audit
from .training import train_epoch,validate_config


def read(path):return json.loads(Path(path).read_text())


def case_config(root,name):
    settings=read(root/'config.json')
    if settings['selection_metric']!='mean_iou_boundary_iou':raise ValueError('Producer-free geometric selection required')
    cases=[case for case in settings['cases'] if case['name']==name]
    if len(cases)!=1:raise ValueError('Unknown prepared case')
    case=cases[0]
    if (type(case['epochs']) is not int or case['epochs']<1 or type(case['early_stopping']) is not bool
            or type(case['patience']) is not int or case['patience']<1):raise ValueError('Invalid stopping budget')
    c={**settings['base_config'],**case,'validation_source':'synthetic','training_source':'synthetic'}
    if c['synthetic_repeats']!=4 or c['image_channels']!=10 or c['unfreeze_on_plateau'] or c['initial_stage']!='decoder':
        raise ValueError('Paired ten-band four-coarse decoder configuration required')
    from .synthetic_v2_data import validate_settings
    validate_settings(c)
    from .epoch_logging import enabled
    enabled(c)
    validate_config(c);return c


def geometry_score(metrics):
    values=[metrics['refined'][k] for k in ('iou','boundary_iou')]
    if any(v is None or not math.isfinite(v) or not 0<=v<=1 for v in values):raise ValueError('Finite IoU and boundary IoU required')
    return .5*sum(values)


class FixedSyntheticValidation(Dataset):
    def __init__(self,base,bank):
        if base.augment or base.load_coarse or not base.rows or any(r['fold']!=4 for r in base.rows):
            raise ValueError('Unaugmented, prediction-free fold4 validation required')
        self.base=base;self.bank=Path(bank);self.rows=base.rows;self.patch_ids=base.patch_ids
        self.model_size=base.model_size;self.pad_width=base.pad_width
    def __len__(self):return len(self.base)
    def set_epoch(self,epoch):
        if epoch!=0:raise ValueError('Synthetic validation bank must remain fixed')
    def native(self,index):
        sample=self.base.native(index);pid=sample['metadata']['patch_id']
        mask=np.load(self.bank/f'masks/{pid}.npy',allow_pickle=False)
        meta=read(self.bank/f'metadata/{pid}.json')
        if (meta['patch_id']!=pid or meta['geographic_fold']!=4 or meta['synthetic_epoch']!=0
                or mask.shape!=sample['target'].shape or not np.isin(mask,[0,1]).all()
                or mask[~sample['valid_mask'].numpy()].any()):raise ValueError('Invalid fixed validation corruption')
        sample['coarse_mask']=torch.from_numpy(mask.astype(bool));sample['coarse_probability']=mask.astype(np.float32)
        sample['metadata']={**sample['metadata'],**meta};return sample
    def __getitem__(self,index):return crop_triplet(self.native(index),self.model_size,self.pad_width,False)


def base_dataset(root,rows,augment=False):
    c=read(root/'config.json')['base_config']
    return SegRefinerDataset(c['coarse_run'],rows,augment,c['model_size'],c['pad_width'],
                            temporal_mode=c.get('temporal_mode','first'),image_channels=c['image_channels'],load_coarse=False)


def prepare_validation_bank(root):
    settings=read(root/'config.json')
    if settings['base_config'].get('synthetic_generator')=='model_agnostic_v2':
        from .synthetic_v2_data import prepare_banks
        return prepare_banks(root)
    rows=read(root/'split_manifest.json')['val']
    if not rows or any(r['fold']!=4 for r in rows):raise ValueError('Only geographic fold4 may validate')
    bank=root/'validation_bank';manifest=bank/'manifest.json'
    if manifest.exists():
        proof=read(manifest)
        if proof['seed']!=settings['validation_seed'] or proof['identity_probability']!=settings['validation_identity_probability']:
            raise ValueError('Validation bank settings changed')
        for relative,sha in proof['files'].items():
            if digest(bank/relative)!=sha:raise ValueError('Validation bank changed')
        return
    base=base_dataset(root,rows);files={};operations={}
    for i,row in enumerate(rows):
        sample=synthetic_sample(base.native(i),settings['validation_seed'],0,0,settings['validation_identity_probability'])
        pid=row['patch_id'];mask=bank/f'masks/{pid}.npy';meta=bank/f'metadata/{pid}.json'
        save_array(mask,sample['coarse_mask'].numpy().astype(np.uint8));save_json(meta,sample['metadata'])
        for path in (mask,meta):files[str(path.relative_to(bank))]=digest(path)
        operation=sample['metadata']['synthetic_operation'];operations[operation]=operations.get(operation,0)+1
    save_json(manifest,dict(seed=settings['validation_seed'],identity_probability=settings['validation_identity_probability'],
              patch_ids=[r['patch_id'] for r in rows],files=files,operations=operations))


def training_dataset(root,c,rows=None):
    from .synthetic_v2_data import VERSION,SyntheticV2Dataset,validate_settings
    base=base_dataset(root,rows if rows is not None else read(root/'split_manifest.json')['train'],True)
    if validate_settings(c)==VERSION:return SyntheticV2Dataset(base,c['seed'],c['splits']['train'])
    return SyntheticCoarseDataset(base,4,c['seed'],c['synthetic_identity_probability'])


def validation_dataset(root):
    if read(root/'config.json')['base_config'].get('synthetic_generator')=='model_agnostic_v2':
        from .synthetic_v2_data import validation_dataset as v2_validation
        return v2_validation(root)
    return FixedSyntheticValidation(base_dataset(root,read(root/'split_manifest.json')['val']),root/'validation_bank')


def verify_campaign(root):
    proof=read(root/'source_provenance.json');settings=read(root/'config.json');c=settings['base_config']
    for relative,sha in proof['files'].items():
        if digest(root/relative)!=sha:raise ValueError('Frozen agnostic source changed: '+relative)
    from .synthetic_v2_data import VERSION,validate_settings,verify_bank
    if validate_settings(c)==VERSION:
        verify_bank(root,'primary');verify_bank(root,'stress')
    from .epoch_logging import enabled,verify_train_monitor
    if enabled(c):verify_train_monitor(root)
    if digest(c['initial_checkpoint'])!=proof['initial_checkpoint_sha256']:raise ValueError('Original pretrained weights changed')
    for relative,sha in read(root/'input_provenance.json')['files'].items():
        if not relative.startswith(('inputs/images/','inputs/targets/')):raise ValueError('Producer predictions cannot enter train/validation provenance')
        if digest(Path(c['coarse_run'])/relative)!=sha:raise ValueError('Training/validation image or target changed')
    splits=read(root/'split_manifest.json');ids={}
    from parcel_cascade.folds import fold_spec
    declared=fold_spec(c.get('split_id',1))
    if c['splits']!=declared:raise ValueError('Configuration differs from official folds')
    for key,folds in declared.items():
        ids[key]={r['patch_id'] for r in splits[key]}
        if not splits[key] or len(ids[key])!=len(splits[key]) or any(r['fold'] not in folds for r in splits[key]):
            raise ValueError('Invalid geographic split')
    if any(ids[a]&ids[b] for a,b in [('train','val'),('train','test'),('val','test')]):raise ValueError('Geographic overlap')


def verify_case(root,name):
    verify_campaign(root);run=root/'trials'/name;summary=read(run/'summary.json');seal=read(run/'completion.json')
    c=case_config(root,name)
    if (read(run/'config.json')!=c or digest(run/'summary.json')!=seal['summary_sha256']
            or digest(run/'config.json')!=seal['config_sha256']):raise ValueError('Case summary/config changed')
    if (summary['case']!=name or summary['source_provenance_sha256']!=digest(root/'source_provenance.json')
            or summary['validation_bank_sha256']!=digest(root/'validation_bank/manifest.json')):
        raise ValueError('Case no longer matches synthetic sources')
    for kind in ('best','last'):
        if digest(run/f'{kind}_model.pth')!=summary[f'{kind}_checkpoint_sha256']:raise ValueError('Case checkpoint changed')
    for relative,sha in seal['files'].items():
        if digest(run/relative)!=sha:raise ValueError('Synthetic validation result changed')
    if not c['early_stopping'] and summary['completed_epoch']!=c['epochs']:raise ValueError('Fixed-epoch case is incomplete')
    if summary['selection_score']!=geometry_score(read(run/'validation_best/metrics.json')):
        raise ValueError('Case selection differs from audited geometry')
    return summary


def seed(value):random.seed(value);np.random.seed(value);torch.manual_seed(value)


def train_case(root,name):
    verify_campaign(root);c=case_config(root,name);run=root/'trials'/name;run.mkdir(parents=True,exist_ok=True)
    if (run/'completion.json').exists():return verify_case(root,name)
    if (run/'config.json').exists() and read(run/'config.json')!=c:raise ValueError('Prepared case changed')
    save_json(run/'config.json',c);torch.set_num_threads(c['cpu_threads']);seed(c['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device=torch.device(c['device']);model=SegRefinerLR(c['initial_checkpoint'],device,c['model_size'],c['pad_width'],image_channels=10)
    configure_stage(model,'decoder');seed(c['seed'])
    opt=build_optimizer(model,c['learning_rate'],c['encoder_learning_rate'],c['weight_decay'],optimizer='adamw')
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2,min_lr=1e-7)
    scaler=torch.amp.GradScaler('cuda',enabled=c['amp'] and device.type=='cuda',init_scale=c['amp_initial_scale'])
    loss_fn=DenoisingLoss(0.).to(device);generator=torch.Generator().manual_seed(c['seed'])
    splits=read(root/'split_manifest.json');train=training_dataset(root,c)
    validation=validation_dataset(root)
    loader=DataLoader(train,batch_size=c['batch_size'],sampler=RandomSampler(train,generator=generator),num_workers=0,
                      pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(c['seed']))
    latest=run/'last_checkpoint.pt';first=1;history=[];best_epoch=0;best_score=-float('inf');best_state=None;wait=0;step=0
    if latest.exists():
        saved=torch.load(latest,map_location='cpu',weights_only=False)
        if saved['config_sha256']!=digest(run/'config.json') or saved['source_provenance_sha256']!=digest(root/'source_provenance.json'):
            raise ValueError('Resume state no longer matches its case/source')
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        restore_rng(saved['rng'],generator);first=saved['epoch']+1;history=saved['history'];best_epoch=saved['best_epoch']
        best_score=saved['best_score'];best_state=saved['best_state'];wait=saved['wait'];step=saved['step'];del saved
        save_checkpoint(run/'best_model.pth',best_state)
    from .epoch_logging import enabled,NullBatchWriter,EpochCurves,training_monitor_dataset,evaluate_monitor
    epoch_logs=enabled(c)
    tb=root/'tensorboard'/name
    writer=NullBatchWriter() if epoch_logs else SummaryWriter(str(tb/'train_batches'),purge_step=step+1 if latest.exists() else None)
    val_writer=SummaryWriter(str(tb/'diagnostics'/'validation' if epoch_logs else tb/'val_synthetic'),purge_step=first if latest.exists() else None)
    curves=EpochCurves(tb/'curves',purge_step=first if latest.exists() else None) if epoch_logs else None
    train_monitor=training_monitor_dataset(root) if epoch_logs else None
    def monitoring(epoch,optimization=None):
        if not epoch_logs:return {}
        print(f'FIXED MONITOR epoch={epoch} train={len(train_monitor)} val={len(validation)}',flush=True)
        values=dict(train=evaluate_monitor(model,train_monitor,c,loss_fn),validation=evaluate_monitor(model,validation,c,loss_fn))
        curves.write(epoch,values['train'],values['validation'],optimization)
        save_json(run/'monitoring'/f'epoch_{epoch:02d}.json',values)
        print(f'EPOCH CURVES epoch={epoch} train_loss={values["train"]["loss"]:.6f} val_loss={values["validation"]["loss"]:.6f}',flush=True)
        return values
    def snapshot(epoch):
        save_checkpoint(latest,dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
          rng=capture_rng(generator),history=history,best_state=best_state,best_epoch=best_epoch,best_score=best_score,wait=wait,step=step,epoch=epoch,
          config_sha256=digest(run/'config.json'),source_provenance_sha256=digest(root/'source_provenance.json')))
        save_json(run/'history.json',history)
    def assess(epoch):
        output=None if epoch_logs else run/'validation_epochs'/f'epoch_{epoch:02d}'
        metrics=probe(model,validation,c,loss_fn,val_writer,epoch,output,expected_fold=c['splits']['val'][0])
        save_json(run/f'validation_epochs/epoch_{epoch:02d}/metrics.json',metrics)
        val_writer.add_scalar('selection/mean_iou_boundary_iou',geometry_score(metrics),epoch);return metrics
    started=time.monotonic()
    try:
        if not latest.exists():
            fixed=monitoring(0)
            baseline=assess(0);best_score=geometry_score(baseline);scheduler.step(best_score)
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};save_checkpoint(run/'best_model.pth',best_state)
            history.append(dict(epoch=0,validation=baseline,score=best_score,best_epoch=0,**({'monitoring':fixed} if epoch_logs else {})));snapshot(0)
        for epoch in range(first,c['epochs']+1):
            if c['early_stopping'] and wait>=c['patience']:break
            print(f'AGNOSTIC {name} epoch={epoch}/{c["epochs"]} synthetic_samples={len(train)}',flush=True)
            train.set_epoch(epoch);layer=model.denoise_model.input_blocks[0][0];before=layer.extra_weight.detach().clone()
            optimization,step=train_epoch(model,loader,opt,scaler,loss_fn,c,epoch,writer,step)
            audit=spectral_audit(model);audit['updates_by_band']=(layer.extra_weight-before).abs().sum((0,2,3)).detach().cpu().tolist()
            if not all(math.isfinite(v) and v>0 for v in audit['updates_by_band']):raise FloatingPointError('All seven new bands must update')
            fixed=monitoring(epoch,optimization)
            metrics=assess(epoch);score=geometry_score(metrics);improved=score>best_score+c['min_delta'];wait=0 if improved else wait+1
            if improved:
                best_epoch=epoch;best_score=score;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            scheduler.step(score)
            history.append(dict(epoch=epoch,optimization=optimization,validation=metrics,score=score,best_epoch=best_epoch,
                                best_score=best_score,wait=wait,spectral_audit=audit,learning_rates=[g['lr'] for g in opt.param_groups],**({'monitoring':fixed} if epoch_logs else {})))
            snapshot(epoch)
            if improved:save_checkpoint(run/'best_model.pth',best_state)
            save_json(run/'progress.json',dict(phase='training',epoch=epoch,best_epoch=best_epoch,wait=wait,score=score,updated_at=time.time()))
        save_checkpoint(run/'last_model.pth',{k:v.detach().cpu() for k,v in model.state_dict().items()})
        model.load_state_dict(best_state)
        with SummaryWriter(str(tb/'confirmation')) as confirmation:
            final=probe(model,validation,c,loss_fn,confirmation,best_epoch,run/'validation_best',expected_fold=c['splits']['val'][0])
        save_json(run/'validation_best/metrics.json',final)
        result=dict(case=name,completed_epoch=history[-1]['epoch'],best_epoch=best_epoch,early_stopping=c['early_stopping'],
                    selection_metric='mean_iou_boundary_iou',selection_score=geometry_score(final),synthetic_validation=final,
                    best_checkpoint_sha256=digest(run/'best_model.pth'),last_checkpoint_sha256=digest(run/'last_model.pth'),
                    training_samples_per_epoch=len(train),validation_patches=len(validation),train_patches=len(splits['train']),
                    validation_bank_sha256=digest(root/'validation_bank/manifest.json'),source_provenance_sha256=digest(root/'source_provenance.json'),
                    test_evaluated=False,seconds_this_execution=time.monotonic()-started)
        if c.get('synthetic_generator')=='model_agnostic_v2':
            from .synthetic_v2_data import validation_dataset as v2_validation
            with SummaryWriter(str(tb/'stress_confirmation')) as stress_writer:
                stress=probe(model,v2_validation(root,'stress'),c,loss_fn,stress_writer,best_epoch,run/'validation_stress',expected_fold=c['splits']['val'][0])
            save_json(run/'validation_stress/metrics.json',stress)
            result.update(synthetic_generator=c['synthetic_generator'],stress_validation=stress,
                          stress_used_for_selection=False,stress_bank_sha256=digest(root/'stress_bank/manifest.json'))
        save_json(run/'summary.json',result)
        files={str(p.relative_to(run)):digest(p) for p in (run/'validation_best').rglob('*') if p.is_file()}
        if (run/'validation_stress').exists():
            files.update({str(p.relative_to(run)):digest(p) for p in (run/'validation_stress').rglob('*') if p.is_file()})
        save_json(run/'completion.json',dict(summary_sha256=digest(run/'summary.json'),config_sha256=digest(run/'config.json'),files=files))
        save_json(run/'progress.json',dict(phase='trained',epoch=result['completed_epoch'],best_epoch=best_epoch,updated_at=time.time()))
        return result
    finally:
        writer.close();val_writer.close()
        if curves is not None:curves.close()
