#!/usr/bin/env python3
"""Real pretrained GPU parity, optimizer/update/resume and memory preflight."""
import argparse
import gc
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from parcel_hrnet.engine import save_json,digest
from parcel_segrefiner.data import SegRefinerDataset
from parcel_segrefiner.model import SegRefinerLR
from parcel_segrefiner.legacy_optimization import configure_stage,build_optimizer,q_sample
from parcel_segrefiner.losses import OverlapDenoisingLoss
from parcel_segrefiner.training import train_epoch
from parcel_segrefiner.channel_preflight import tested_config,source_hashes,validate_certificate


def run(settings,output):
    source=Path(settings['source_training_run'])
    c=json.loads((source/'config.json').read_text())
    if not torch.cuda.is_available():raise RuntimeError('Real CUDA preflight required')
    torch.set_num_threads(c['cpu_threads'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    splits=json.loads((source/'split_manifest.json').read_text())['rows']
    # Train a few true batches; parity uses validation, never fold 5 arrays.
    rows=splits['train'][:c['batch_size']*3]
    val=next(row for row in splits['val'] if row['coarse_area']>=512)
    def dataset(rows,channels,augment=False):
        return SegRefinerDataset(c['coarse_run'],rows,augment,c['model_size'],c['pad_width'],c['temporal_mode'],image_channels=channels)
    proof=dict(status='running',tested_config=tested_config(c,settings),source_files=source_hashes(ROOT),
               initial_checkpoint_sha256=digest(c['initial_checkpoint']),variants={},test_evaluated=False,
               train_patch_ids=[r['patch_id'] for r in rows],validation_patch_id=val['patch_id'])
    save_json(output,proof)
    reference_logits=[];reference_probability=None;reference_mask=None
    for channels,name in ((3,'rgb'),(10,'ten_bands')):
        random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed'])
        model=SegRefinerLR(c['initial_checkpoint'],'cuda',c['model_size'],c['pad_width'],image_channels=channels)
        data=dataset([val],channels);sample=data.native(0);cropped=data[0]
        images=cropped['image'][None].cuda();coarse=cropped['coarse_mask'][None].float().cuda()
        max_difference=0.
        with torch.inference_mode():
            for step in range(6):
                logits=model.denoise_model(torch.cat((images,coarse),1),torch.tensor([step],device='cuda'))
                if channels==3:reference_logits.append(logits.cpu())
                else:
                    difference=(logits.cpu()-reference_logits[step]).abs().max().item()
                    max_difference=max(max_difference,difference)
                    torch.testing.assert_close(logits.cpu(),reference_logits[step],atol=2e-4,rtol=2e-4)
            native_start=time.monotonic()
            mask,probability=model.refine(sample['image'],sample['coarse_mask'].numpy(),seed=c['seed']+val['patch_id'])
            torch.cuda.synchronize();native_seconds=time.monotonic()-native_start
            if channels==3:reference_mask=mask;reference_probability=probability
            else:
                np.testing.assert_array_equal(mask,reference_mask)
                np.testing.assert_allclose(probability,reference_probability,atol=2e-4,rtol=2e-4)
                proof['full_network_equivalent']=True;proof['native_predictions_equivalent']=True
        del images,coarse,logits
        configure_stage(model,'decoder')
        optimizer=build_optimizer(model,c['learning_rate'],c['encoder_learning_rate'],c['weight_decay'])
        scaler=torch.amp.GradScaler('cuda',enabled=c['amp'])
        loss_fn=OverlapDenoisingLoss(0.,0.).cuda()
        layer=model.denoise_model.input_blocks[0][0]
        if channels==10:
            before=layer.extra_weight.detach().clone();buffers={key:value.detach().clone() for key,value in layer.named_buffers()}
        loader=DataLoader(dataset(rows,channels,True),batch_size=c['batch_size'],num_workers=0)
        torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        with SummaryWriter(str(output.parent/'spectral_preflight_tensorboard'/name)) as writer:
            metrics,_=train_epoch(model,loader,optimizer,scaler,loss_fn,c,1,writer,0)
        torch.cuda.synchronize()
        result=dict(finite=bool(np.isfinite(metrics['loss'])),loss=metrics['loss'],batches=len(loader),
                    train_seconds=time.monotonic()-start,seconds_per_native_patch=native_seconds,
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        if channels==10:
            result['updates_by_band']=(layer.extra_weight.detach()-before).abs().sum((0,2,3)).cpu().tolist()
            result['original_buffers_unchanged']=all(torch.equal(buffers[key],value) for key,value in layer.named_buffers())
            # Roundtrip model + optimizer from CPU tensors and stage transitions.
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            opt_state=optimizer.state_dict()
            model.load_state_dict(state,strict=True);optimizer.load_state_dict(opt_state)
            del state,opt_state
            for stage in ('late_encoder','decoder'):
                configure_stage(model,stage)
                if not layer.extra_weight.requires_grad:raise RuntimeError('Spectral parameter frozen after stage/resume')
            batch=next(iter(loader));image=batch['image'].cuda();target=batch['target'].cuda();valid=batch['valid_mask'].cuda()
            coarse=batch['coarse_mask'].cuda();t=torch.zeros(image.shape[0],dtype=torch.long,device='cuda')
            optimizer.zero_grad(set_to_none=True);before_resume=layer.extra_weight.detach().clone()
            with torch.autocast('cuda',enabled=c['amp']):logits=model.denoise_model(torch.cat((image,q_sample(target,coarse,valid,t)),1),t)
            loss,_=loss_fn(logits,target,valid);scaler.scale(loss).backward();scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],c['grad_clip'])
            scaler.step(optimizer);scaler.update()
            if not ((layer.extra_weight-before_resume).abs().sum((0,2,3))>0).all():raise RuntimeError('No spectral update after resume')
            if not all(torch.equal(buffers[key],value) for key,value in layer.named_buffers()):raise RuntimeError('RGB/mask buffers changed')
            proof['optimizer_resume_verified']=True
            result['max_initial_logit_difference']=max_difference
            del image,target,valid,coarse,t,logits,loss,before_resume,before,buffers,batch
        proof['variants'][name]=result;save_json(output,proof)
        print(name,json.dumps(result),flush=True)
        del model,optimizer,scaler,loss_fn,layer,loader,data,sample,cropped
        gc.collect();torch.cuda.empty_cache()
    proof['status']='passed'
    validate_certificate(proof,tested_config(c,settings),source_hashes(ROOT))
    save_json(output,proof)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.config.read_text()),args.output)
