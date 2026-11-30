#!/usr/bin/env python3
"""Real pretrained parity and AMP updates for the three-class cascade."""
from pathlib import Path
import json
import gc
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from parcel_cascade.model import build_model
from parcel_cascade.three_class_model import build_three_class_model
from parcel_cascade.three_class_data import ThreeClassDataset
from parcel_cascade.three_class_loss import ThreeClassGDLLoss
from parcel_cascade.losses import OUTPUT_NAMES
from parcel_hrnet.engine import save_json


def run_preflight(config,splits,output):
    c=config['training'];torch.set_num_threads(c['cpu_threads'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    records=[];reference=None
    for mode in ('rgb','10bands'):
        random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed'])
        data=ThreeClassDataset(config['coarse_run'],splits['train'][:c['batch_size']],mode,True,c['photometric'],c['seed']);data.set_epoch(1)
        native=ThreeClassDataset(config['coarse_run'],splits['val_full'][:1],mode).native(0)
        model=build_three_class_model(config['initial_checkpoint'],mode,c['device']).eval()
        binary=build_model(config['initial_checkpoint'],mode,c['device']).eval()
        image=native['model_image'][None].to(c['device']);coarse=native['coarse_input'][None].to(c['device'])
        differences={}
        with torch.inference_mode():
            a=model(image,coarse);b=binary(image,coarse[:,1:2])
            for name in OUTPUT_NAMES:
                differences[name]=float((a[name][:,1:2]-b[name]).abs().max())
                torch.testing.assert_close(a[name][:,1:2],b[name],atol=2e-4,rtol=2e-4)
            probabilities=a['out_224'].float().softmax(1).cpu()
            if reference is None:reference=probabilities
            else:torch.testing.assert_close(probabilities,reference,atol=2e-4,rtol=2e-4)
        del binary,a,b,image,coarse;gc.collect();torch.cuda.empty_cache()
        random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed'])
        batch=next(iter(DataLoader(data,batch_size=c['batch_size'])))
        batch={k:v.to(c['device']) for k,v in batch.items() if isinstance(v,torch.Tensor)}
        if not ((batch['target']==2)&batch['valid_mask']).any():raise ValueError('Margin-positive preflight batch required')
        model.train();criterion=ThreeClassGDLLoss().to(c['device'])
        optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
        scaler=torch.amp.GradScaler('cuda',enabled=c['amp'],init_scale=1024.)
        heads=[model.final_28[-1],model.final_56[-1],model.final_21]
        before=[head.weight[2].detach().clone() for head in heads]
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast('cuda',enabled=c['amp']):out=model(batch['image'],batch['coarse_mask'])
        for name in OUTPUT_NAMES:out[name].retain_grad()
        loss,parts=criterion(out,batch['target'],batch['valid_mask'])
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite multiclass GDL')
        scaler.scale(loss).backward();scaler.unscale_(optimizer)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),c['grad_clip'])
        if not torch.isfinite(norm):raise FloatingPointError('Nonfinite multiclass gradients')
        gradients={name:float(out[name].grad[:,2].abs().sum()) for name in OUTPUT_NAMES}
        if not all(v>0 and np.isfinite(v) for v in gradients.values()):raise ValueError('Margin must supervise every head')
        if out['out_224'].grad.permute(0,2,3,1)[~batch['valid_mask']].any():raise ValueError('Direct final-head void supervision detected')
        extra_gradient=float(model.feats.conv1.weight.grad[:,3:10].abs().sum()) if mode=='10bands' else None
        if extra_gradient is not None and extra_gradient<=0:raise ValueError('Spectral bands not learning')
        scaler.step(optimizer);scaler.update()
        updates=[float((head.weight[2].detach()-old).abs().sum()) for head,old in zip(heads,before)]
        if not all(v>0 and np.isfinite(v) for v in updates):raise ValueError('Margin classifiers did not update')
        record=dict(input=mode,loss=parts,gradient_norm=float(norm),margin_gradient_by_output=gradients,
            margin_classifier_updates=updates,extra_band_gradient=extra_gradient,crop_logit_max_difference=differences,
            peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,batch_size=c['batch_size'])
        records.append(record);print('PREFLIGHT3',json.dumps(record),flush=True)
        del model,optimizer,scaler,criterion,out,loss,batch,heads,before;gc.collect();torch.cuda.empty_cache()
    result=dict(valid=True,three_classes=True,rgb_ten_band_initial_equivalence=True,results=records,test_evaluated=False)
    save_json(output,result);return result
