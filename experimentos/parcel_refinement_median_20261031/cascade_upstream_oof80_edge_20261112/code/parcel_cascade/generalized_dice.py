"""Sudre et al. (2017), binary GDL_v, with void-aware per-sample reduction.

https://pmc.ncbi.nlm.nih.gov/articles/PMC7610921/
Absent-class policy follows NiftyNet: replace infinite inverse volumes with
the largest finite class weight. Normalize both weights to avoid tiny sums.
"""
import torch


def masked_generalized_dice_loss(logits,target,valid):
    if logits.ndim!=4 or logits.shape[1]!=1 or logits.shape!=target.shape or logits.shape!=valid.shape:
        raise ValueError('Expected matching binary [B,1,H,W] tensors')
    with torch.autocast(logits.device.type,enabled=False):
        mask=valid.bool();p=torch.where(mask,logits.float(),0.).sigmoid()
        y=torch.where(mask,target.float(),0.)
        probabilities=torch.cat((1-p,p),1)*mask
        reference=torch.cat((1-y,y),1)*mask
        volume=reference.sum((2,3))
        finite_weights=torch.where(volume>0,volume.clamp_min(1.).pow(-2),0.)
        largest=finite_weights.amax(1,keepdim=True)
        weights=torch.where(volume>0,finite_weights,largest)
        weights=weights/largest.clamp_min(torch.finfo(torch.float32).tiny)
        intersection=(probabilities*reference).sum((2,3))
        denominator=(weights*(probabilities.sum((2,3))+volume)).sum(1)
        numerator=2*(weights*intersection).sum(1)
        values=1-(numerator+1e-6)/(denominator+1e-6)
        present=mask.flatten(1).any(1)
        return (values*present).sum()/present.sum().clamp_min(1)
