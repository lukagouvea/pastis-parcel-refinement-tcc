"""Five presentations: 80/20 or entirely real, with replayable producer draws."""
import numpy as np
import torch

from parcel_cascade.data import CascadeDataset
from parcel_segrefiner.data import SegRefinerDataset,crop_triplet
from .data import aggressive_mask

PRODUCERS=('hrnet','unet2d')


def producer_for(seed,epoch,patch_id,slot,slots=4):
    if slots not in (4,5) or any(type(v) is not int or v<0 for v in (seed,epoch,patch_id,slot)) or slot>=slots:
        raise ValueError('Nonnegative integer sampling keys and a valid real slot required')
    rng=np.random.default_rng(np.random.SeedSequence([20261110,seed,epoch,patch_id,slot]))
    return PRODUCERS[int(rng.integers(2))]


class ProducerMixedCascade(CascadeDataset):
    def __init__(self,roots,rows,seed=42,augment=True,real_only=False,train_folds=(1,2,3)):
        if set(roots)!=set(PRODUCERS) or not rows or any(r['fold'] not in train_folds for r in rows):
            raise ValueError('Both producers and training folds1–3 required')
        if type(real_only) is not bool:raise ValueError('Boolean real_only required')
        self.real_only=real_only
        super().__init__(roots['unet2d'],rows,'10bands',augment=augment,seed=seed,load_coarse=False)
        self.sources={name:CascadeDataset(roots[name],rows,'10bands',input_run=roots['unet2d']) for name in PRODUCERS}
        self.set_epoch(0)

    def __len__(self):return len(self.rows)*5

    def set_epoch(self,epoch):
        super().set_epoch(epoch);self.synthetic_records={};self.consumed={}

    def native(self,index):
        if type(index) is not int or not 0<=index<len(self):raise IndexError(index)
        patch,slot=divmod(index,5);pid=int(self.rows[patch]['patch_id'])
        if slot<4 or self.real_only:
            producer=producer_for(self.seed,self.epoch,pid,slot,slots=5 if self.real_only else 4)
            sample=self.sources[producer].native(patch);source=producer+'_oof'
        else:
            sample=self.synthetic_native(patch);source='synthetic_strong'
            mask,detail=aggressive_mask(sample['target'].numpy(),sample['valid_mask'].numpy(),self.seed,self.epoch,pid)
            sample['coarse_mask']=torch.from_numpy(mask.copy());sample['coarse_probability']=mask.astype(np.float32)
            sample['metadata']['synthetic_detail']=detail;self.synthetic_records[pid]=detail
        sample['metadata'].update(mixture_slot=slot,mixture_source=source)
        key=(pid,slot)
        if key in self.consumed:raise ValueError('Mixture presentation consumed twice in one epoch')
        self.consumed[key]=dict(patch_id=pid,slot=slot,epoch=self.epoch,source=source)
        return sample

    def synthetic_native(self,index):return super().native(index)


class ProducerMixedSegRefiner(ProducerMixedCascade):
    """Same native mask schedule with SegRefiner normalization and crops."""
    def __init__(self,roots,rows,seed=42,augment=True,real_only=False,train_folds=(1,2,3),model_size=256,pad_width=20):
        if set(roots)!=set(PRODUCERS) or not rows or any(r['fold'] not in train_folds for r in rows):
            raise ValueError('Both producers and declared training folds required')
        if type(real_only) is not bool:raise ValueError('Boolean real_only required')
        self.rows=rows;self.seed=seed;self.augment=augment;self.real_only=real_only
        self.model_size=model_size;self.pad_width=pad_width
        self.base=SegRefinerDataset(roots['unet2d'],rows,image_channels=10,temporal_mode='median',load_coarse=False)
        self.sources={name:SegRefinerDataset(roots['unet2d'],rows,image_channels=10,temporal_mode='median',coarse_root=roots[name]) for name in PRODUCERS}
        self.set_epoch(0)

    def synthetic_native(self,index):return self.base.native(index)
    def __getitem__(self,index):return crop_triplet(self.native(index),self.model_size,self.pad_width,self.augment)


def source_audit(data):
    expected={(int(r['patch_id']),slot) for r in data.rows for slot in range(5)}
    synthetic_ids=set() if data.real_only else {int(r['patch_id']) for r in data.rows}
    if set(data.consumed)!=expected or set(data.synthetic_records)!=synthetic_ids:
        raise ValueError('Incomplete consumed-slot/synthetic coverage')
    records=[data.consumed[key] for key in sorted(data.consumed)]
    counts={key:sum(r['source']==key for r in records) for key in ['hrnet_oof','unet2d_oof','synthetic_strong']}
    return dict(counts=counts,records=records,synthetic_records=[data.synthetic_records[k] for k in sorted(data.synthetic_records)])
