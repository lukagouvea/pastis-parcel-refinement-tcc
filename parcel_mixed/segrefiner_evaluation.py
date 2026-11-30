"""Native six-step SegRefiner evaluation with per-patch geometry and edits."""
import time
import numpy as np
import torch
from parcel_hrnet.engine import save_json,save_array
from parcel_segrefiner.metrics import PairedMetrics
from parcel_segrefiner.data import crop_triplet
from parcel_segrefiner.legacy_optimization import q_sample
from parcel_segrefiner.training import log_metrics
from parcel_cascade.preservation import transition_counts


@torch.inference_mode()
def evaluate(model,data,criterion,c,epoch=0,writer=None,output=None,record_path=None,expected_fold=4):
    if any(r['fold']!=expected_fold for r in data.rows):raise ValueError('Unexpected inference fold')
    model.eval();meter=PairedMetrics(c['boundary_tolerance_pixels']);device=next(model.parameters()).device
    totals={};records=[];sums={};nloss=0;empty=tiny=0;started=time.monotonic()
    for index in range(len(data)):
        s=data.native(index);pid=s['metadata']['patch_id'];coarse=s['coarse_mask'].numpy();target=s['encoded_target']
        refined,p=model.refine(s['image'],coarse,seed=(c['seed']+pid)%(2**63))
        if not np.array_equal(refined,p>=.5) or not np.isfinite(p).all():raise ValueError('Invalid native mask/probability')
        meter.update(coarse,refined,target,s['coarse_probability'],p)
        patch=PairedMetrics(c['boundary_tolerance_pixels']);patch.update(coarse,refined,target,s['coarse_probability'],p);metrics=patch.compute()
        edits=transition_counts(coarse,refined,target)
        for key,value in edits.items():
            if key!='harmful_edit_fraction':totals[key]=totals.get(key,0)+value
        records.append(dict(patch_id=pid,**edits,coarse=metrics['coarse'],refined=metrics['refined']))
        cropped=crop_triplet(s,data.model_size,data.pad_width,False)
        batch={k:v[None].to(device) for k,v in cropped.items() if isinstance(v,torch.Tensor)}
        if batch['valid_mask'].any():
            generator=torch.Generator(device=device).manual_seed((c['seed']+pid)%(2**63));t=torch.tensor([pid%6],device=device)
            noisy=q_sample(batch['target'],batch['coarse_mask'],batch['valid_mask'],t,generator)
            logits=model.denoise_model(torch.cat((batch['image'],noisy),1),t)
            if getattr(criterion,'requires_original_coarse',False):
                _,parts=criterion(logits,batch['target'],batch['valid_mask'],batch['coarse_mask'])
            else:_,parts=criterion(logits,batch['target'],batch['valid_mask'])
            for key in criterion.component_names:
                if not np.isfinite(parts[key]):raise ValueError('Nonfinite validation loss')
                sums[key]=sums.get(key,0.)+parts[key]
            nloss+=1
        empty+=int(not coarse.any());tiny+=int(0<int(coarse.sum())<512)
        if output is not None:
            save_array(output/f'masks/{pid}.npy',refined.astype(np.uint8));save_array(output/f'probabilities/{pid}.npy',p)
        if (index+1)%32==0 or index+1==len(data):print(f'SEG DUAL EVAL epoch={epoch} patch={index+1}/{len(data)} seconds={time.monotonic()-started:.1f}',flush=True)
    totals['harmful_edit_fraction']=totals['introduced_errors']/max(totals['changed_valid_pixels'],1)
    result=meter.compute();result.update({k:v/max(nloss,1) for k,v in sums.items()})
    result.update(preservation=totals,patches=len(data),seconds=time.monotonic()-started,empty_masks_kept=empty,nonempty_below_512_refined=tiny)
    if output is not None:save_json(output/'per_patch.json',records);save_json(output/'metrics.json',result)
    if record_path is not None:save_json(record_path,records)
    if writer:log_metrics(writer,result,epoch)
    return result
