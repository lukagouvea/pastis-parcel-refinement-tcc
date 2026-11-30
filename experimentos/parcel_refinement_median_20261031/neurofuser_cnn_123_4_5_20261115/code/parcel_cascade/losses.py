import torch
import torch.nn.functional as F
from parcel_segrefiner.losses import masked_tanimoto_loss
from parcel_segrefiner.delineation_losses import (masked_dice_loss,masked_boundary_dice_loss,masked_edge_loss,masked_distance_boundary_loss)
from parcel_segrefiner.legacy_optimization import DenoisingLoss
from .generalized_dice import masked_generalized_dice_loss

OUTPUT_NAMES=('out_224','out_28','out_56','out_28_2','out_28_3','out_56_2')
LOSSES=('native','bce','bce_tanimoto','dice','bce_dice','bce_boundary','bce_boundary_dice','bce_edge','gdl')


class CascadeLoss(torch.nn.Module):
    def __init__(self,name):
        super().__init__()
        if name not in LOSSES:raise ValueError('Unknown Cascade loss')
        self.name=name;self.sobel=DenoisingLoss(0.)
    def forward(self,outputs,target,valid):
        target=torch.where(valid.bool(),target.float(),0.);valid=valid.bool()
        if set(OUTPUT_NAMES)-set(outputs):raise ValueError('All six Cascade heads are required')
        zero=outputs['out_224'].float().sum()*0.
        parts=dict(bce=zero,l1=zero,l2=zero,sobel=zero)
        ce_weights=(0,1,.5,1,1,.5);l_weights=(1,0,.25,0,0,.25)
        funcs={'bce_tanimoto':('tanimoto',masked_tanimoto_loss),'dice':('dice',masked_dice_loss),'bce_dice':('dice',masked_dice_loss),
               'bce_boundary':('boundary',masked_distance_boundary_loss),'bce_boundary_dice':('boundary_dice',masked_boundary_dice_loss),'bce_edge':('edge',masked_edge_loss),'gdl':('gdl',masked_generalized_dice_loss)}
        total=zero
        for index,key in enumerate(OUTPUT_NAMES):
            logits=outputs[key].float()
            if logits.shape!=target.shape:raise ValueError('Cascade head/target shape mismatch')
            bce=(F.binary_cross_entropy_with_logits(logits,target,reduction='none')*valid).sum()/valid.sum().clamp_min(1)
            p=logits.sigmoid()
            if self.name=='native':
                l1=((p-target).abs()*valid).sum()/valid.sum().clamp_min(1)
                l2=((p-target).square()*valid).sum()/valid.sum().clamp_min(1)
                parts['bce']=parts['bce']+ce_weights[index]*bce
                parts['l1']=parts['l1']+l_weights[index]*l1;parts['l2']=parts['l2']+l_weights[index]*l2
                total=total+ce_weights[index]*bce+l_weights[index]*(l1+l2)
            else:
                parts['bce']=parts['bce']+bce/6
                if self.name not in ('dice','gdl'):total=total+bce/6
                if self.name in funcs:
                    component,function=funcs[self.name];value=function(logits,target,valid)/6
                    total=total+value;parts[component]=parts.get(component,zero)+value
        if self.name=='native':
            # avg-pool 3x3 followed by Sobel 3x3 has a full 5x5 support.
            support=F.max_pool2d((~valid).float(),5,1,2)==0
            edge=(self.sobel.texture(outputs['out_224'].float().sigmoid())-self.sobel.texture(target)).abs()
            parts['sobel']=(edge*support).sum()/support.sum().clamp_min(1)
            total=total+5*parts['sobel']
        return total,dict(loss=float(total.detach()),**{k:float(v.detach()) for k,v in parts.items()},valid_pixels=int(valid.sum()))
