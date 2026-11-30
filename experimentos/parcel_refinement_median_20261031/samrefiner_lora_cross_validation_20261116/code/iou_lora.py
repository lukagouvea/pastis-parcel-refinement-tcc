"""Minimal last-layer IoU adaptation; mask generation remains frozen."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import ndimage

class IoULoRA(nn.Module):
    def __init__(self,base,rank=4,alpha=1.):
        super().__init__()
        if rank<1 or not math.isfinite(alpha) or alpha<=0:raise ValueError('Positive rank and alpha required')
        self.base=base.requires_grad_(False);self.rank=rank;self.alpha=float(alpha)
        self.A=nn.Parameter(base.weight.new_empty(rank,base.in_features))
        self.B=nn.Parameter(base.weight.new_zeros(base.out_features,rank))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
    def forward(self,x):return self.base(x)+(F.linear(F.linear(x,self.A),self.B))*(self.alpha/self.rank)
    def adapter_state(self):
        return dict(rank=self.rank,alpha=self.alpha,A=self.A.detach().cpu().clone(),B=self.B.detach().cpu().clone())
    def load_adapter(self,state):
        if state['rank']!=self.rank or state['alpha']!=self.alpha:raise ValueError('Adapter configuration mismatch')
        with torch.no_grad():
            for name in ['A','B']:
                value=state[name]
                if value.shape!=getattr(self,name).shape or not torch.isfinite(value).all():raise ValueError('Invalid adapter tensor')
                getattr(self,name).copy_(value)

def ranking_loss(scores,quality,margin=.02):
    if scores.shape!=quality.shape or scores.ndim!=2 or not torch.isfinite(quality).all():raise ValueError('Finite aligned candidate qualities required')
    best=quality.argmax(1,keepdim=True);best_quality=quality.gather(1,best)
    active=quality<best_quality-1e-6
    return (F.relu(scores-scores.gather(1,best)+margin)*active).sum(1).mean()

def candidate_geometry(masks,target,tolerance=2):
    masks=np.asarray(masks,bool);target=np.asarray(target);valid=target!=19;truth=(target==1)&valid
    if masks.ndim!=3 or masks.shape[1:]!=target.shape:raise ValueError('Aligned candidates required')
    def band(mask):
        edge=(mask&~ndimage.binary_erosion(mask,structure=np.ones((3,3))))&valid
        return ndimage.binary_dilation(edge,structure=np.ones((3,3)),iterations=tolerance)&valid
    btruth=band(truth);counts=[];ious=[]
    for mask in masks:
        pred=mask&valid;bp=band(pred);i=int((pred&truth).sum());u=int((pred|truth).sum())
        counts.append([i,u,int((bp&btruth).sum()),int((bp|btruth).sum())]);ious.append(i/max(u,1) if valid.any() else float('nan'))
    return np.asarray(counts,np.int64),np.asarray(ious,np.float64)

def geometry_score(counts,choice):
    selected=np.asarray(counts)[np.arange(len(choice)),choice].sum(0)
    return .5*(selected[0]/max(selected[1],1)+selected[2]/max(selected[3],1))
