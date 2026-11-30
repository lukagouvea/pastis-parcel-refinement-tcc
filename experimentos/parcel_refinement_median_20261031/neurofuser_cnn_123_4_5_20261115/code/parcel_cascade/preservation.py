"""Penalize harmful final-head changes without using GT to filter inference."""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from parcel_hrnet.engine import save_json,save_array
from parcel_segrefiner.metrics import PairedMetrics
from parcel_segrefiner.agnostic import geometry_score
from .losses import CascadeLoss


class PreservationLoss(torch.nn.Module):
    def __init__(self,weight,margin=.25):
        super().__init__()
        if not math.isfinite(weight) or weight<0 or not math.isfinite(margin) or margin<0:
            raise ValueError('Finite nonnegative preservation weight/margin required')
        self.weight=float(weight);self.margin=float(margin);self.base=CascadeLoss('bce')

    def forward(self,outputs,target,valid,coarse):
        if coarse.shape!=target.shape or not torch.all((coarse==-1)|(coarse==1)):
            raise ValueError('Coarse must be aligned signed−1/+1 tensor')
        base,parts=self.base(outputs,target,valid)
        truth=target>.5;correct=valid.bool()&((coarse>0)==truth)
        sign=truth.float()*2-1
        penalty=(F.relu(self.margin-sign*outputs['out_224'].float())*correct).sum()/correct.sum().clamp_min(1)
        total=base if self.weight==0 else base+self.weight*penalty
        return total,dict(loss=float(total.detach()),base_bce=parts['bce'],preservation_penalty=float(penalty.detach()),
            valid_pixels=parts['valid_pixels'],preserve_pixels=int(correct.sum()),error_pixels=int((valid.bool()&~correct).sum()))


def transition_counts(coarse,refined,target):
    coarse=np.asarray(coarse);refined=np.asarray(refined);target=np.asarray(target)
    if (coarse.shape!=target.shape or refined.shape!=target.shape or not np.isin(coarse,[0,1]).all()
            or not np.isin(refined,[0,1]).all() or not np.isin(target,[0,1,2,19]).all()):
        raise ValueError('Matching binary masks and encoded target required')
    coarse=coarse.astype(bool);refined=refined.astype(bool);truth=target==1;valid=target!=19
    change=(coarse!=refined)&valid
    fixed=int((change&(refined==truth)).sum());harm=int((change&(refined!=truth)).sum());n=int(change.sum())
    return dict(valid_pixels=int(valid.sum()),changed_valid_pixels=n,fixed_errors=fixed,introduced_errors=harm,
        net_errors_removed=fixed-harm,harmful_edit_fraction=harm/n if n else None,
        original_errors=int(((coarse!=truth)&valid).sum()),remaining_errors=int(((refined!=truth)&valid).sum()))


def eligible(metrics,baseline,retention=.9):
    if not math.isfinite(retention) or not 0<retention<=1:raise ValueError('Retention must be in (0,1]')
    if metrics['preservation']['fixed_errors']+1e-12<retention*baseline['preservation']['fixed_errors']:return False
    for key in ['iou','boundary_iou','ap']:
        value=metrics['refined'][key];reference=baseline['refined'][key]
        if value is None or not math.isfinite(value) or value+1e-12<reference:return False
    return True


def rank(metrics,baseline,retention=.9,epoch=0):
    if not eligible(metrics,baseline,retention):return None
    p=metrics['preservation']
    return (-p['introduced_errors'],p['fixed_errors']-p['introduced_errors'],geometry_score(metrics),metrics['refined']['ap'],-epoch)


def pick(candidates,baseline,retention=.9):
    winner=dict(name='baseline',epoch=0,metrics=baseline)
    best=rank(baseline,baseline,retention)
    for candidate in candidates:
        m=candidate['metrics'];score=rank(m,baseline,retention,candidate['epoch'])
        if (score is not None and m['preservation']['introduced_errors']<baseline['preservation']['introduced_errors']
                and score>best):winner=candidate;best=score
    return winner


@torch.inference_mode()
def evaluate(model,data,criterion,c,epoch=0,writer=None,output=None,record_path=None,expected_fold=4):
    if type(expected_fold) is not int or expected_fold not in range(1,6) or any(r['fold']!=expected_fold for r in data.rows):
        raise ValueError('Only the declared evaluation fold may be evaluated')
    model.eval();device=next(model.parameters()).device;meter=PairedMetrics(c['boundary_tolerance_pixels'])
    sums={};nloss=0;records=[];totals={};started=time.monotonic()
    for i in range(len(data)):
        sample=data.native(i);pid=sample['metadata']['patch_id'];coarse=sample['coarse_mask'].numpy()
        image=sample['model_image'][None].to(device);signed=sample['coarse_mask'][None,None].float().to(device)*2-1
        target=sample['target'][None,None].float().to(device);valid=sample['valid_mask'][None,None].to(device)
        with torch.autocast(device.type,enabled=c['amp'] and device.type=='cuda'):outputs=model(image,signed)
        loss,parts=criterion(outputs,target,valid,signed)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite preservation evaluation loss')
        if parts['valid_pixels']:
            nloss+=1
            for key in ['loss','base_bce','preservation_penalty']:sums[key]=sums.get(key,0.)+parts[key]
        probability=outputs['out_224'][0,0].float().sigmoid().cpu().numpy();refined=probability>=.5
        meter.update(coarse,refined,sample['encoded_target'],sample['coarse_probability'],probability)
        patch_meter=PairedMetrics(c['boundary_tolerance_pixels'])
        patch_meter.update(coarse,refined,sample['encoded_target'],sample['coarse_probability'],probability)
        patch_metrics=patch_meter.compute()
        counts=transition_counts(coarse,refined,sample['encoded_target'])
        for key,value in counts.items():
            if key!='harmful_edit_fraction':totals[key]=totals.get(key,0)+value
        records.append(dict(patch_id=pid,**counts,**{side:{key:patch_metrics[side][key] for key in ['tp','fp','fn','iou','boundary_iou','precision','recall','ap','ar']}
                                                  for side in ['coarse','refined']}))
        if output is not None:
            save_array(output/f'masks/{pid}.npy',refined.astype(np.uint8));save_array(output/f'probabilities/{pid}.npy',probability)
        if (i+1)%64==0 or i+1==len(data):print(f'PRESERVE EVAL epoch={epoch} patches={i+1}/{len(data)} seconds={time.monotonic()-started:.1f}',flush=True)
    if not nloss:raise ValueError('No valid evaluation pixels')
    totals['harmful_edit_fraction']=totals['introduced_errors']/totals['changed_valid_pixels'] if totals['changed_valid_pixels'] else None
    result=meter.compute();result.update(preservation=totals,loss_components={k:v/nloss for k,v in sums.items()},patches=len(data),seconds=time.monotonic()-started)
    if output is not None:
        save_json(output/'metrics.json',result);save_json(output/'per_patch.json',records)
    if record_path is not None:save_json(record_path,records)
    if writer:
        from .engine import log_metrics
        log_metrics(writer,result,epoch)
        for key,value in totals.items():
            if value is not None:writer.add_scalar('preservation/'+key,value,epoch)
    return result
