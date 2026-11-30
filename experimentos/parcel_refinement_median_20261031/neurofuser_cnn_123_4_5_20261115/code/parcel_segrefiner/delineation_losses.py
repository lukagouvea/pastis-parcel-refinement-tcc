"""Binary Dice and contour objectives; all reductions exclude unknown labels.

The distance objective adapts Kervadec et al. (MIDL 2019): mean(p * phi_GT).
Here phi uses only known inner contours, with distances normalized by the ROI
diagonal. The contour Dice and L1 are explicit local ablations, not claims to
reproduce another architecture's full training procedure.
"""
import math
import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F
from .legacy_optimization import DenoisingLoss


def _probability_target(logits, target, valid):
    if logits.shape != target.shape or logits.shape != valid.shape or logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError('Expected matching binary [B,1,H,W] tensors')
    mask = valid.bool()
    return torch.where(mask, logits.float(), 0.).sigmoid(), torch.where(mask, target.float(), 0.), mask


def _sample_mean(values, present):
    return (values * present).sum() / present.sum().clamp_min(1)


def _dice(p, y, mask):
    p = p * mask; y = y * mask
    return (2*(p*y).flatten(1).sum(1)+1e-6) / (p.flatten(1).sum(1)+y.flatten(1).sum(1)+1e-6)


def masked_dice_loss(logits, target, valid):
    """Macro soft Dice of crop and background, then mean over valid samples."""
    with torch.autocast(logits.device.type, enabled=False):
        p,y,mask = _probability_target(logits,target,valid)
        values = 1-.5*(_dice(p,y,mask)+_dice(1-p,1-y,mask))
        return _sample_mean(values,mask.flatten(1).any(1))


def soft_inner_boundary(value, valid):
    """3x3 inner morphological contour and support unaffected by any void.

    Max-pool's -inf padding makes the minimum ignore outside-image entries,
    rather than introducing background at the artificial crop border.
    """
    value = torch.where(valid.bool(), value.float(), 0.)
    support = F.max_pool2d((~valid.bool()).float(),3,1,1)==0
    minimum = -F.max_pool2d(-value,3,1,1)
    return (value-minimum).clamp_min(0.)*support, support


def masked_boundary_dice_loss(logits,target,valid):
    with torch.autocast(logits.device.type,enabled=False):
        p,y,mask = _probability_target(logits,target,valid)
        pe,support = soft_inner_boundary(p,mask)
        ye,_ = soft_inner_boundary(y,mask)
        return _sample_mean(1-_dice(pe,ye,support),support.flatten(1).any(1))


def masked_edge_loss(logits,target,valid):
    """Balanced contour-pixel L1, separately averaging edge/non-edge pixels."""
    with torch.autocast(logits.device.type,enabled=False):
        p,y,mask = _probability_target(logits,target,valid)
        pe,support = soft_inner_boundary(p,mask)
        ye,_ = soft_inner_boundary(y,mask)
        error = (pe-ye).abs()
        positive = (ye>0)&support; negative = (~positive)&support
        counts = [m.flatten(1).sum(1) for m in (positive,negative)]
        means = [(error*m).flatten(1).sum(1)/n.clamp_min(1) for m,n in zip((positive,negative),counts)]
        classes = (counts[0]>0).int()+(counts[1]>0).int()
        return _sample_mean((means[0]+means[1])/classes.clamp_min(1),classes>0)


def masked_distance_boundary_loss(logits,target,valid):
    """Signed-distance boundary loss, zero for components without known edges.

    Compute Euclidean distances to valid inner GT contours independently in
    connected valid components. Void cannot seed a contour or bridge components.
    """
    with torch.autocast(logits.device.type,enabled=False):
        p,y,mask = _probability_target(logits,target,valid)
        ye,support = soft_inner_boundary(y,mask)
        targets = (y.detach().cpu().numpy()[:,0]>.5)
        borders = (ye.detach().cpu().numpy()[:,0]>.5)
        masks = mask.detach().cpu().numpy()[:,0]
        safe = support.detach().cpu().numpy()[:,0]
        maps = np.zeros(targets.shape,dtype=np.float32)
        usable = np.zeros(targets.shape,dtype=bool)
        diagonal = math.hypot(*targets.shape[-2:])
        for index in range(len(targets)):
            components,count = ndimage.label(masks[index])
            for component in range(1,count+1):
                region = components==component
                boundary = borders[index]&region
                if not boundary.any():continue
                distance = ndimage.distance_transform_edt(~boundary)/diagonal
                region = region&safe[index]
                maps[index][region] = (distance*(1-2*targets[index].astype(np.int8)))[region]
                usable[index] |= region
        phi = torch.from_numpy(maps[:,None]).to(p.device)
        use = torch.from_numpy(usable[:,None]).to(p.device)
        values = (p*phi).flatten(1).sum(1)/use.flatten(1).sum(1).clamp_min(1)
        return _sample_mean(values,use.flatten(1).any(1))


class ParcelDelineationLoss(DenoisingLoss):
    """Explicit regional/contour ablation; legacy texture remains disabled."""
    def __init__(self,bce_weight=1.,dice_weight=0.,boundary_weight=0.,boundary_dice_weight=0.,edge_weight=0.):
        super().__init__(0.)
        self.weights=dict(bce=bce_weight,dice=dice_weight,boundary=boundary_weight,boundary_dice=boundary_dice_weight,edge=edge_weight)
        if any(not math.isfinite(w) or w<0 for w in self.weights.values()) or not any(self.weights.values()):
            raise ValueError('At least one positive, finite, nonnegative loss weight required')
        self.component_names=('loss','bce','texture')+tuple(k for k in ('dice','boundary','boundary_dice','edge') if self.weights[k])

    def forward(self,logits,target,valid):
        bce,parts = super().forward(logits,target,valid)
        total = self.weights['bce']*bce
        functions=dict(dice=masked_dice_loss,boundary=masked_distance_boundary_loss,boundary_dice=masked_boundary_dice_loss,edge=masked_edge_loss)
        for name,function in functions.items():
            if self.weights[name]:
                component = function(logits,target,valid)
                total = total+self.weights[name]*component
                parts[name] = float(component.detach())
        parts['loss'] = float(total.detach())
        return total,parts


class OriginalErrorBCEEdgeLoss(torch.nn.Module):
    """BCE weighted by original coarse errors; identical unweighted Edge term."""
    requires_original_coarse=True
    component_names=('loss','bce','bce_unweighted','texture','edge','original_error_fraction','weighted_error_fraction')

    def __init__(self,error_weight=3.):
        super().__init__()
        if not math.isfinite(error_weight) or error_weight<1:raise ValueError('Original-error weight must be finite and >=1')
        self.error_weight=float(error_weight)

    def forward(self,logits,target,valid,original_coarse=None):
        if (original_coarse is None or original_coarse.shape!=target.shape or logits.shape!=target.shape
                or valid.shape!=target.shape or not torch.all((original_coarse==0)|(original_coarse==1))):
            raise ValueError('Aligned original binary coarse required before denoising mixture')
        with torch.autocast(logits.device.type,enabled=False):
            mask=valid.bool();y=torch.where(mask,target.float(),0.)
            errors=(original_coarse.bool()!=(y>.5))&mask
            weights=torch.where(errors,self.error_weight,1.)*mask
            bce_map=F.binary_cross_entropy_with_logits(logits.float(),y,reduction='none')
            bce=(bce_map*weights).sum()/weights.sum().clamp_min(1)
            unweighted=(bce_map*mask).sum()/mask.sum().clamp_min(1)
            edge=masked_edge_loss(logits,y,mask)
            total=bce+edge
            parts=dict(loss=float(total.detach()),bce=float(bce.detach()),bce_unweighted=float(unweighted.detach()),texture=0.,
                edge=float(edge.detach()),original_error_fraction=float(errors.sum()/mask.sum().clamp_min(1)),
                weighted_error_fraction=float((weights*errors).sum()/weights.sum().clamp_min(1)),valid_pixels=int(mask.sum()))
        return total,parts
