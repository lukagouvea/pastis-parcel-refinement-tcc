"""Sudre GDL_v over background/crop/margin; void never becomes a class."""
import torch
import torch.nn.functional as F
from .losses import OUTPUT_NAMES


def masked_multiclass_gdl(logits,target,valid):
    if logits.ndim!=4 or logits.shape[1]!=3 or target.shape!=logits.shape[:1]+logits.shape[2:] or valid.shape!=target.shape:
        raise ValueError('Expected logits [B,3,H,W], target/valid [B,H,W]')
    with torch.autocast(logits.device.type,enabled=False):
        mask=valid.bool();safe=torch.where(mask,target.long(),0)
        if ((safe<0)|(safe>=3)).any():raise ValueError('Known targets must be background/crop/margin')
        probabilities=torch.where(mask[:,None],logits.float(),0.).softmax(1)*mask[:,None]
        reference=F.one_hot(safe,3).permute(0,3,1,2).float()*mask[:,None]
        volume=reference.sum((2,3));finite=torch.where(volume>0,volume.clamp_min(1).pow(-2),0.)
        largest=finite.amax(1,keepdim=True)
        weights=torch.where(volume>0,finite,largest)/largest.clamp_min(torch.finfo(torch.float32).tiny)
        intersection=(probabilities*reference).sum((2,3))
        numerator=2*(weights*intersection).sum(1)
        denominator=(weights*(volume+probabilities.sum((2,3)))).sum(1)
        values=1-(numerator+1e-6)/(denominator+1e-6)
        present=mask.flatten(1).any(1)
        return (values*present).sum()/present.sum().clamp_min(1)


class ThreeClassGDLLoss(torch.nn.Module):
    def forward(self,outputs,target,valid):
        if set(OUTPUT_NAMES)-set(outputs):raise ValueError('All six three-class heads required')
        loss=sum(masked_multiclass_gdl(outputs[name],target,valid) for name in OUTPUT_NAMES)/6
        return loss,dict(loss=float(loss.detach()),gdl=float(loss.detach()),valid_pixels=int(valid.sum()))
