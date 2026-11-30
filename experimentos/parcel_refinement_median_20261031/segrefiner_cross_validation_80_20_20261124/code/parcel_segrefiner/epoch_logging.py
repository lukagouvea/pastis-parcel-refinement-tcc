"""Matched, deterministic train/validation monitoring on an epoch axis."""
from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from torch.utils.tensorboard import SummaryWriter

from parcel_hrnet.engine import digest,save_array,save_json
from .data import SegRefinerDataset,crop_triplet
from .legacy_optimization import q_sample
from .synthetic_v2 import VERSION,generate_mask


def read(path):return json.loads(Path(path).read_text())


def logging_policy():
    return dict(version='epoch_aligned_v1',batch_scalars=False,train_monitor_seed=1741,
                retain_epoch_predictions=False)


def enabled(c):
    value=c.get('epoch_logging')
    if value is None:return False
    if value!=logging_policy():raise ValueError('Unknown epoch logging policy')
    if c.get('synthetic_generator')!=VERSION:raise ValueError('Matched epoch monitoring requires synthetic v2')
    return True


def validate_cases(request):
    paired=[dict(name='early_stop',epochs=30,early_stopping=True,patience=6),
            dict(name='long_60',epochs=60,early_stopping=False,patience=6)]
    mode=request.get('execution_mode','paired')
    if mode=='paired' and request['cases']==paired:return mode
    if (mode=='single_60' and request.get('synthetic_generator')==VERSION
            and request.get('epoch_logging')==logging_policy()
            and request['cases']==[dict(name='long_60',epochs=60,early_stopping=False,patience=6)]):return mode
    raise ValueError('Use the historical paired cases or explicit v2 single_60 with epoch logging')


def _train_base(root):
    c=read(root/'config.json')['base_config'];rows=read(root/'split_manifest.json')['train']
    if not rows or any(r['fold'] not in c['splits']['train'] for r in rows):raise ValueError('Training monitor requires folds1–3')
    if len({r['patch_id'] for r in rows})!=len(rows):raise ValueError('Duplicate training monitor patches')
    return SegRefinerDataset(c['coarse_run'],rows,False,c['model_size'],c['pad_width'],
                            temporal_mode=c.get('temporal_mode'),image_channels=c['image_channels'],load_coarse=False)


def verify_train_monitor(root):
    root=Path(root);c=read(root/'config.json')['base_config']
    if not enabled(c):raise ValueError('Epoch logging must be enabled')
    proof=read(root/'train_monitor_bank/manifest.json');rows=read(root/'split_manifest.json')['train']
    expected={f'{kind}/{r["patch_id"]}.{extension}' for r in rows for kind,extension in (('masks','npy'),('metadata','json'))}
    if (proof.get('policy')!=logging_policy() or proof.get('patch_ids')!=[r['patch_id'] for r in rows]
            or set(proof['files'])!=expected or proof.get('generator')!=VERSION):
        raise ValueError('Training monitor provenance changed')
    for relative,sha in proof['files'].items():
        if digest(root/'train_monitor_bank'/relative)!=sha:raise ValueError('Training monitoring bank changed')
    return proof


def prepare_train_monitor(root):
    root=Path(root);c=read(root/'config.json')['base_config']
    if not enabled(c):return
    bank=root/'train_monitor_bank'
    if (bank/'manifest.json').exists():verify_train_monitor(root);return
    if bank.exists() and any(bank.iterdir()):raise ValueError('Training monitor destination must be empty')
    rows=read(root/'split_manifest.json')['train'];_train_base(root);files={}
    for row in rows:
        pid=int(row['patch_id']);encoded=np.load(Path(c['coarse_run'])/f'inputs/targets/{pid}.npy',allow_pickle=False)
        if encoded.ndim!=2 or not np.isin(encoded,[0,1,2,19]).all():raise ValueError('Invalid monitoring target')
        mask,detail=generate_mask(encoded==1,encoded!=19,c['epoch_logging']['train_monitor_seed'],0,pid,pid%4,'primary')
        save_array(bank/f'masks/{pid}.npy',mask.astype(np.uint8))
        save_json(bank/f'metadata/{pid}.json',dict(patch_id=pid,fold=row['fold'],epoch=0,detail=detail))
        for kind,extension in (('masks','npy'),('metadata','json')):
            relative=f'{kind}/{pid}.{extension}';files[relative]=digest(bank/relative)
    save_json(bank/'manifest.json',dict(generator=VERSION,policy=logging_policy(),files=files,
        patch_ids=[r['patch_id'] for r in rows],producer_predictions_accessed=False,
        used_for_selection=False,used_for_optimization=False))
    verify_train_monitor(root)


class FixedTrainingMonitor(Dataset):
    def __init__(self,root):
        self.root=Path(root);verify_train_monitor(self.root);self.base=_train_base(self.root)
        self.rows=self.base.rows;self.patch_ids=self.base.patch_ids
        self.model_size=self.base.model_size;self.pad_width=self.base.pad_width
    def __len__(self):return len(self.base)
    def set_epoch(self,epoch):
        if epoch!=0:raise ValueError('Training monitor must remain fixed')
    def native(self,index):
        sample=self.base.native(index);pid=sample['metadata']['patch_id'];bank=self.root/'train_monitor_bank'
        mask=np.load(bank/f'masks/{pid}.npy',allow_pickle=False);meta=read(bank/f'metadata/{pid}.json')
        if (meta['patch_id']!=pid or meta['fold']!=sample['metadata']['geographic_fold'] or meta['epoch']!=0
                or mask.shape!=sample['target'].shape or not np.isin(mask,[0,1]).all()
                or mask[~sample['valid_mask'].numpy()].any()):raise ValueError('Invalid fixed training monitor')
        sample['coarse_mask']=torch.from_numpy(mask.astype(bool));sample['coarse_probability']=mask.astype(np.float32)
        return sample
    def __getitem__(self,index):return crop_triplet(self.native(index),self.model_size,self.pad_width,False)


def training_monitor_dataset(root):return FixedTrainingMonitor(root)


@torch.inference_mode()
def evaluate_monitor(model,dataset,c,loss_fn):
    """Full-dataset pixel-weighted loss; local RNGs leave training RNG intact.

    Both splits use the same deterministic crop, t=patch_id%6 and per-patch
    Bernoulli transition. Metrics refer to the denoising head, not native refine.
    """
    was_training=model.training;model.eval();device=next(model.parameters()).device
    loader=DataLoader(dataset,batch_size=c['batch_size'],shuffle=False,num_workers=0,
                      generator=torch.Generator().manual_seed(c['seed']))
    bce_sum=texture_sum=0.;pixels=texture_pixels=tp=fp=fn=patches=0
    try:
        for batch in loader:
            ids=batch['patch_id'].tolist()
            image=batch['image'].to(device);target=batch['target'].to(device);valid=batch['valid_mask'].to(device)
            coarse=batch['coarse_mask'].to(device);t=torch.tensor([pid%6 for pid in ids],device=device)
            noisy=torch.cat([q_sample(target[i:i+1],coarse[i:i+1],valid[i:i+1],t[i:i+1],
                torch.Generator(device=device).manual_seed((c['seed']+pid)%(2**63))) for i,pid in enumerate(ids)])
            with torch.autocast(device.type,enabled=c['amp'] and device.type=='cuda'):
                logits=model.denoise_model(torch.cat((image,noisy),1),t)
            _,comp=loss_fn(logits,target,valid)
            if not all(np.isfinite(comp[key]) for key in ('loss','bce','texture')):raise FloatingPointError('Nonfinite fixed monitor loss')
            bce_sum+=comp['bce']*comp['valid_pixels'];texture_sum+=comp['texture']*comp['texture_pixels']
            pixels+=comp['valid_pixels'];texture_pixels+=comp['texture_pixels'];patches+=len(ids)
            pred=logits>=0;truth=target.bool();valid=valid.bool()
            tp+=int((pred&truth&valid).sum());fp+=int((pred&~truth&valid).sum());fn+=int((~pred&truth&valid).sum())
        if not pixels:raise ValueError('No valid pixels in fixed monitoring split')
        bce=bce_sum/pixels;texture=texture_sum/max(texture_pixels,1)
        return dict(loss=bce+loss_fn.texture_weight*texture,bce=bce,texture=texture,
                    iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,
                    patches=patches,valid_pixels=pixels,texture_pixels=texture_pixels)
    finally:model.train(was_training)


class NullBatchWriter:
    def add_scalar(self,*args,**kwargs):pass
    def close(self):pass


class EpochCurves:
    def __init__(self,root,purge_step=None):
        self.writers={side:SummaryWriter(str(Path(root)/side),purge_step=purge_step) for side in ('train','validation','optimization')}
    def write(self,epoch,train,validation,optimization=None):
        for side,values in (('train',train),('validation',validation)):
            for tag,key in (('loss/total','loss'),('loss/bce','bce'),('loss/texture','texture'),
                            ('metrics/denoising_iou','iou'),('metrics/denoising_dice','dice')):
                self.writers[side].add_scalar(tag,values[key],epoch)
        if optimization is not None:
            self.writers['optimization'].add_scalar('loss/online_epoch_mean',optimization['loss'],epoch)
        for writer in self.writers.values():writer.flush()
    def close(self):
        for writer in self.writers.values():writer.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
