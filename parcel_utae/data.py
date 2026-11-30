"""Hashed full temporal sequences with training-only pixel normalization."""
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader,RandomSampler

from parcel_hrnet.data import split_rows,FOLDS
from parcel_hrnet.engine import digest,save_json


def read(path):return json.loads(Path(path).read_text())


def days(dates,reference='2018-09-01'):
    origin=datetime.strptime(reference,'%Y-%m-%d')
    return [(datetime.strptime(str(x),'%Y%m%d')-origin).days for x in dates]


def prepare_sequences(root,c):
    root=Path(root);rows=read(root/'inputs/manifest.json')['rows'];records=[]
    for n,row in enumerate(rows,1):
        pid=row['patch_id'];path=Path(c['dataset_root'])/f'DATA_S2/S2_{pid}.npy';out=root/f'temporal_inputs/records/{pid}.json'
        if digest(root/f'inputs/targets/{pid}.npy')!=row['target_sha256']:raise ValueError('Target changed')
        raw_sha=digest(path)
        if out.exists():
            record=read(out)
            if (record['raw_sha256']!=raw_sha or any(record[k]!=row[k] for k in ['patch_id','fold','dates','target_sha256','image_sha256'])):
                raise ValueError('Previously scanned temporal input changed')
        else:
            raw=np.load(path,mmap_mode='r',allow_pickle=False);target=np.load(root/f'inputs/targets/{pid}.npy',mmap_mode='r',allow_pickle=False)
            if digest(root/f'inputs/targets/{pid}.npy')!=row['target_sha256']:raise ValueError('Target changed')
            if raw.ndim!=4 or raw.shape[1]!=10 or raw.shape[0]!=len(row['dates']) or raw.shape[2:]!=target.shape or not np.isfinite(raw).all():raise ValueError('Invalid temporal shape/dates/values')
            record=dict(**row,raw_sha256=raw_sha,shape=list(raw.shape),dtype=str(raw.dtype),temporal_pixels=int(raw.shape[0]*raw.shape[2]*raw.shape[3]),
                temporal_sums=raw.sum((0,2,3),dtype=np.float64).tolist(),temporal_squared_sums=np.einsum('tchw,tchw->c',raw,raw,dtype=np.float64,optimize=False).tolist(),
                day_offsets=days(row['dates'],c['reference_date']))
            save_json(out,record)
        records.append(record)
        if n%100==0 or n==len(rows):print(f'TEMPORAL INVENTORY {n}/{len(rows)}',flush=True)
    manifest=dict(temporal_mode='series',reference_date=c['reference_date'],median_display_manifest_sha256=digest(root/'inputs/manifest.json'),rows=records)
    destination=root/'temporal_inputs/manifest.json'
    if destination.exists():
        if read(destination)!=manifest:raise ValueError('Temporal manifest changed')
    else:save_json(destination,manifest)
    return manifest


def verify_sequences(root,c):
    root=Path(root);manifest=read(root/'temporal_inputs/manifest.json')
    if manifest['reference_date']!=c['reference_date'] or manifest['temporal_mode']!='series' or manifest['median_display_manifest_sha256']!=digest(root/'inputs/manifest.json'):raise ValueError('Temporal manifest identity changed')
    for r in manifest['rows']:
        if digest(Path(c['dataset_root'])/f'DATA_S2/S2_{r["patch_id"]}.npy')!=r['raw_sha256']:raise ValueError('Raw time series changed')
        if digest(root/f'inputs/targets/{r["patch_id"]}.npy')!=r['target_sha256']:raise ValueError('Parcel target changed')
    return manifest


class TemporalDataset(Dataset):
    def __init__(self,root,c,rows,normalization):
        self.root=Path(root);self.c=c;self.rows=rows
        self.mean=np.asarray(normalization['mean'],np.float32)[None,:,None,None]
        self.std=np.asarray(normalization['std'],np.float32)[None,:,None,None]
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        r=self.rows[index];pid=r['patch_id']
        raw=np.load(Path(self.c['dataset_root'])/f'DATA_S2/S2_{pid}.npy',allow_pickle=False)
        if list(raw.shape)!=r['shape'] or not np.isfinite(raw).all():raise ValueError('Invalid temporal sample')
        image=(raw.astype(np.float32)-self.mean)/self.std
        if (image==0).all(axis=(1,2,3)).any():raise ValueError('Real acquisition collides with zero padding sentinel')
        target=np.load(self.root/f'inputs/targets/{pid}.npy',allow_pickle=False)
        if not np.isin(target,[0,1,2,19]).all():raise ValueError('Invalid parcel target')
        return dict(image=torch.from_numpy(image),positions=torch.tensor(r['day_offsets'],dtype=torch.long),target=torch.from_numpy(target.astype(np.int64)),
            patch_id=pid,geographic_fold=r['fold'],source_dates=json.dumps(r['dates']))


def collate(samples):
    t=max(len(s['image']) for s in samples);shape=samples[0]['image'].shape[1:]
    x=torch.zeros((len(samples),t,*shape),dtype=torch.float32);positions=torch.zeros((len(samples),t),dtype=torch.long)
    for i,s in enumerate(samples):
        length=len(s['image']);x[i,:length]=s['image'];positions[i,:length]=s['positions']
    return dict(image=x,positions=positions,target=torch.stack([s['target'] for s in samples]),
        patch_id=torch.tensor([s['patch_id'] for s in samples]),geographic_fold=torch.tensor([s['geographic_fold'] for s in samples]),source_dates=[s['source_dates'] for s in samples])


def datasets_for(root,c,split):
    root=Path(root);parts=split_rows(read(root/'temporal_inputs/manifest.json')['rows'],split);train=parts['train']
    count=sum(r['temporal_pixels'] for r in train);mean=np.sum([r['temporal_sums'] for r in train],0)/count
    std=np.sqrt(np.maximum(np.sum([r['temporal_squared_sums'] for r in train],0)/count-mean**2,1e-12))
    normalization=dict(source='All temporal pixels from training patches only',train_folds=FOLDS[split]['train'],mean=mean.tolist(),std=std.tolist())
    manifest=dict(folds=FOLDS[split],patch_ids={k:[r['patch_id'] for r in v] for k,v in parts.items()},normalization=normalization,
        temporal_manifest_sha256=digest(root/'temporal_inputs/manifest.json'))
    return {name:TemporalDataset(root,c,rows,normalization) for name,rows in parts.items()},manifest


def make_loader(dataset,c,training,generator):
    kwargs=dict(batch_size=c['batch_size'] if training else c['eval_batch_size'],num_workers=c['num_workers'],collate_fn=collate,
        pin_memory=c['device'].startswith('cuda'),generator=torch.Generator().manual_seed(c['seed']))
    if training:kwargs['sampler']=RandomSampler(dataset,generator=generator)
    if c['num_workers']:kwargs.update(prefetch_factor=1,persistent_workers=True)
    return DataLoader(dataset,**kwargs)
