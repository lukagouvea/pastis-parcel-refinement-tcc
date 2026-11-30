"""Exact per-patch 80/20 mixture, shared across Cascade and SegRefiner."""
import numpy as np
import torch

from parcel_cascade.data import CascadeDataset
from parcel_segrefiner.data import SegRefinerDataset
from parcel_segrefiner.synthetic_v2 import apply_operation, _measure

VERSION = 'aggressive_compositions_v1'
RECIPES = (
    ('boundary','holes','region_add'), ('shift','component_drop','blobs'),
    ('split','region_add','boundary'), ('merge','holes','shift'),
    ('resample','component_drop','blobs'), ('boundary','shift'),
    ('holes','split'), ('merge','region_add'),
)


def aggressive_mask(target, valid, seed, epoch, patch_id):
    target, valid = np.asarray(target), np.asarray(valid)
    if (target.ndim != 2 or target.shape != valid.shape or not target.size
            or not np.isin(target,[0,1]).all() or not np.isin(valid,[0,1]).all()):
        raise ValueError('Matching nonempty binary target/validity required')
    if any(type(v) is not int or v < 0 for v in (seed,epoch,patch_id)):
        raise ValueError('Nonnegative integer sampling keys required')
    valid=valid.astype(bool);target=target.astype(bool)&valid
    meta=dict(generator=VERSION,domain='train',seed=seed,epoch=epoch,patch_id=patch_id,
              requested_band=[.20,.55] if target.any() else [.15,.40],
              metric='iou' if target.any() else 'fp_fraction',in_band=False)
    if not valid.any():
        return target.copy(),{**meta,**_measure(target,target,valid), 'fallback':'no_valid_pixels','attempts':0,'recipe':[]}
    rng=np.random.default_rng(np.random.SeedSequence([20261109,seed,epoch,patch_id]))
    best=None;distance=float('inf')
    for attempt in range(1,33):
        recipe=RECIPES[int(rng.integers(len(RECIPES)))];strength=float(rng.uniform(.55,1.))
        candidate=target.copy()
        for operation in recipe:
            candidate=apply_operation(candidate,target,valid,rng,operation,strength)
        values=_measure(candidate,target,valid);score=values[meta['metric']]
        lo,hi=meta['requested_band'];accepted=lo<=score<=hi
        detail={**meta,**values,'in_band':bool(accepted),'attempts':attempt,'recipe':list(recipe),'strength':strength,'fallback':None}
        if accepted:return candidate,detail
        gap=max(lo-score,score-hi,0.)
        if gap<distance:best=(candidate,detail);distance=gap
    candidate,detail=best
    return candidate,{**detail,'fallback':'closest_of_32','attempts':32}


def mix_sample(sample, slot, seed, epoch):
    sample['metadata']={**sample['metadata'],'mixture_slot':slot,
                        'mixture_source':'unet2d_oof' if slot<4 else 'synthetic_strong'}
    if slot==4:
        mask,detail=aggressive_mask(sample['target'].numpy(),sample['valid_mask'].numpy(),seed,epoch,
                                    int(sample['metadata']['patch_id']))
        sample['coarse_mask']=torch.from_numpy(mask.copy())
        sample['coarse_probability']=mask.astype(np.float32)
        sample['metadata']['synthetic_detail']=detail
    return sample


class Mixture:
    def _validate_rows(self):
        if not self.rows or any(r['fold'] not in (1,2,3) for r in self.rows):
            raise ValueError('Only folds1–3 may train')
    def __len__(self):return len(self.rows)*5
    def set_epoch(self,epoch):
        if type(epoch) is not int or epoch<0:raise ValueError('Nonnegative integer epoch required')
        self.epoch=epoch;self.synthetic_records={}
    def native(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        patch,slot=divmod(index,5)
        sample=mix_sample(super().native(patch),slot,self.seed,self.epoch)
        if slot==4:self.synthetic_records[int(sample['metadata']['patch_id'])]=sample['metadata']['synthetic_detail']
        return sample


class MixedCascade(Mixture,CascadeDataset):
    def __init__(self,cache,rows,seed=42,augment=True):
        CascadeDataset.__init__(self,cache,rows,'10bands',augment=augment,seed=seed)
        self._validate_rows();self.set_epoch(0)


class MixedSegRefiner(Mixture,SegRefinerDataset):
    def __init__(self,cache,rows,seed=42,augment=True,model_size=256,pad_width=20):
        SegRefinerDataset.__init__(self,cache,rows,augment=augment,model_size=model_size,pad_width=pad_width,
                                  temporal_mode='median',image_channels=10)
        self.seed=seed;self._validate_rows();self.set_epoch(0)
