#!/usr/bin/env python3
"""Fine-tune Cascade/SegRefiner on authorized existing U-Net2D OOF + strong masks."""
import argparse
from datetime import datetime,timezone
import math
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from parcel_hrnet.engine import digest,save_json
from parcel_mixed import campaign as audit
from parcel_mixed import engine as e
from parcel_mixed.data import aggressive_mask

def now():return datetime.now(timezone.utc).isoformat()


def prepare(root,request):
    if (root/'source_provenance.json').exists():
        if audit.read(root/'config.json')['request']!=request:raise ValueError('Prepared request differs')
        verify(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('Destination must be empty')
    if (request.get('existing_oof_authorized') is not True or request.get('indirect_test_fold_dependency') is not True
            or request['epochs']!=30 or request['patience']!=6):raise ValueError('Explicit existing-OOF 30/patience6 protocol required')
    from parcel_cascade.agnostic import verify_training as verify_cascade
    from parcel_segrefiner.agnostic import verify_case
    cascade=Path(request['cascade_source']);seg=Path(request['segrefiner_source']);unet=Path(request['unet_source'])
    selected={'cascade':verify_cascade(cascade),'segrefiner':verify_case(seg,'long_60')}
    runs={'cascade':cascade/'training','segrefiner':seg/'trials/long_60'}
    source_sha=digest(unet/'source_provenance.json');up=audit.read(unet/'coarse/provenance_audit.json')
    if (not up['valid'] or up['patches']!=2433 or up['producers']!=[1,2,3,4,5]
            or up['source_provenance_sha256']!=source_sha or audit.read(unet/'queue_status.json')['status']!='completed'):
        raise ValueError('Completed existing U-Net2D OOF dataset required')
    checkpoints={}
    for fold in range(1,6):
        checkpoint=unet/f'training/fold_{fold}/best_checkpoint.pt';sha=digest(checkpoint)
        if sha!=audit.read(unet/f'training/fold_{fold}/summary.json')['checkpoint_sha256']:raise ValueError('Original producer checkpoint changed')
        checkpoints[fold]=sha
    manifest=audit.read(unet/'inputs/manifest.json')
    if manifest['temporal_mode']!='median':raise ValueError('Ten-band temporal median required')
    splits={key:[{k:r[k] for k in ['patch_id','fold','dates']} for r in manifest['rows'] if r['fold'] in folds]
            for key,folds in [('train',(1,2,3)),('val',(4,)),('test',(5,))]}
    from parcel_cascade.agnostic import validate_splits
    validate_splits(splits)
    if {k:len(v) for k,v in splits.items()}!=dict(train=1455,val=482,test=496):raise ValueError('Complete outer split1 required')
    configs={};checkpoint_proofs={}
    for name,run in runs.items():
        c=audit.read(run/'config.json');c.pop('epoch_logging',None)
        c.update(warm_start=str(run/'best_model.pth'),coarse_run=str(unet),epochs=30,patience=6,min_delta=1e-4,
                 learning_rate=request['learning_rates'][name],training_source='oof',mixed_coarse_ratio=dict(unet2d_oof=.8,synthetic_strong=.2),
                 selection_source='real_oof_fold4',image_channels=10,synthetic_generator='aggressive_compositions_v1',
                 synthetic_identity_probability=0.,synthetic_repeats=1,presentations_per_patch=5,
                 name=f'{name}_unet_oof80_strong20',early_stopping=True,validation_source='real_oof',
                 synthetic_policy=dict(iou_band=[.2,.55],empty_fp_band=[.15,.40],max_attempts=32,strength_range=[.55,1.]))
        if name=='segrefiner':c.update(encoder_learning_rate=c['learning_rate']*.1,initial_stage='decoder',unfreeze_on_plateau=False)
        if digest(c['warm_start'])!=selected[name]['best_checkpoint_sha256']:raise ValueError('Synthetic selected warm start changed')
        configs[name]=c
        checkpoint_proofs[name]=dict(initial_sha256=digest(c['initial_checkpoint']),warm_sha256=digest(c['warm_start']),
            selected_synthetic_epoch=selected[name]['best_epoch'],source_completion_sha256=digest(run/'completion.json'))
    source_rows={r['patch_id']:r for r in manifest['rows']};inputs={};test_inputs={};exposures={};severity=[]
    from scripts.evaluate_segrefiner_hrnet import validate_arrays
    for split in ['train','val','test']:
        for row in splits[split]:
            pid=row['patch_id'];meta_rel=f'coarse/official_out_of_fold/metadata/{pid}.json';meta=audit.read(unet/meta_rel)
            exposure=audit.audit_oof_metadata(row,meta,source_sha,checkpoints)
            p=test_inputs if split=='test' else inputs
            p[meta_rel]=digest(unet/meta_rel)
            for kind,hashkey in [('images','image_sha256'),('targets','target_sha256')]:
                rel=f'inputs/{kind}/{pid}.npy';expected=source_rows[pid][hashkey]
                if split!='test' and digest(unet/rel)!=expected:raise ValueError('Shared input changed')
                p[rel]=expected
            for kind in ['masks','classes','probabilities']:
                rel=f'coarse/official_out_of_fold/{kind}/{pid}.npy';expected=meta['artifacts_sha256'][kind]
                if split!='test' and digest(unet/rel)!=expected:raise ValueError('Original OOF coarse changed')
                p[rel]=expected
            if split!='test':
                image=np.load(unet/f'inputs/images/{pid}.npy',allow_pickle=False);target=np.load(unet/f'inputs/targets/{pid}.npy',allow_pickle=False)
                mask=np.load(unet/f'coarse/official_out_of_fold/masks/{pid}.npy',allow_pickle=False)
                classes=np.load(unet/f'coarse/official_out_of_fold/classes/{pid}.npy',allow_pickle=False)
                prob=np.load(unet/f'coarse/official_out_of_fold/probabilities/{pid}.npy',allow_pickle=False)
                validate_arrays(image,target,mask,classes,prob)
                for key,value in exposure.items():exposures[key]=exposures.get(key,0)+int(value)
                if split=='train' and len(severity)<64:
                    _,detail=aggressive_mask(target==1,target!=19,42,1,pid);severity.append(detail)
    if shutil.disk_usage(root.parent).free<15*2**30:raise OSError('15 GiB free on SSD required')
    root.mkdir(parents=True,exist_ok=True)
    settings=dict(request=request,models=configs,coarse_run=str(unet),existing_oof_authorized=True,indirect_test_fold_dependency=True,
        independent_outer_test=False,selection_metric='mean_iou_boundary_iou',mixture_ratio=dict(unet2d_oof=.8,synthetic_strong=.2))
    save_json(root/'config.json',settings);save_json(root/'split_manifest.json',splits)
    save_json(root/'input_provenance.json',dict(files=inputs));save_json(root/'test_input_provenance.json',dict(files=test_inputs,arrays_opened=False))
    save_json(root/'oof_provenance.json',dict(source=str(unet),source_sha256=source_sha,audit_sha256=digest(unet/'coarse/provenance_audit.json'),
        user_instruction='Use existing OOF dataset; do not regenerate coarses',indirect_test_fold_dependency=True,producer_exposure_counts_train_and_val=exposures))
    for name in ['parcel_mixed','parcel_cascade','parcel_segrefiner','parcel_hrnet','parcel_unet2d','scripts','tests','configs']:
        shutil.copytree(ROOT/name,root/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    script=root/'code/scripts/run_unet_mixed_refiners.py'
    queue=[dict(name=name,command=[sys.executable,'-u',str(script),name,'--root',str(root)])
           for name in ['preflight','cascade','segrefiner','test_cascade','test_segrefiner','report']]
    save_json(root/'queue.json',queue)
    files={str(p.relative_to(root)):digest(p) for p in (root/'code').rglob('*') if p.is_file()}
    for n in ['config.json','split_manifest.json','input_provenance.json','test_input_provenance.json','oof_provenance.json','queue.json']:files[n]=digest(root/n)
    save_json(root/'source_provenance.json',dict(files=files,checkpoints=checkpoint_proofs,created_at=now()))
    save_json(root/'prepared.json',dict(counts={k:len(v) for k,v in splits.items()},source_counts_per_epoch=dict(unet2d_oof=5820,synthetic_strong=1455),
        samples_per_epoch=7275,epochs=30,patience=6,test_evaluated=False,existing_oof_reused=True,new_producers_trained=False,
        severity_audit=dict(patches=len(severity),mean_iou=float(np.mean([d['iou'] for d in severity])),
                            accepted=sum(d['in_band'] for d in severity),fallbacks=sum(not d['in_band'] for d in severity)),
        indirect_test_fold_dependency=True,independent_outer_test=False))
    verify(root);print('PREPARED',audit.read(root/'prepared.json'),flush=True)


def validate_preflight(root,proof=None):
    proof=audit.read(root/'gpu_preflight.json') if proof is None else proof
    if not proof.get('valid') or proof['source_sha256']!=digest(root/'source_provenance.json') or set(proof['models'])!=set(e.MODELS):
        raise ValueError('Invalid preflight source/models')
    for name,p in proof['models'].items():
        if (p.get('finite') is not True or not math.isfinite(p['head_update_l1']) or p['head_update_l1']<=0
                or p.get('warm_start_verified') is not True or set(p['sources'])!={'unet2d_oof','synthetic_strong'}
                or len(p['extra_band_updates'])!=7 or any(not math.isfinite(v) or v<=0 for v in p['extra_band_updates'])):
            raise ValueError('Finite warm-start model/head/seven-band updates required: '+name)


def preflight(root):
    import torch,time
    from torch.utils.data import DataLoader,Subset
    from parcel_segrefiner.epoch_logging import NullBatchWriter
    if (root/'gpu_preflight.json').exists():validate_preflight(root);return
    if not torch.cuda.is_available():raise RuntimeError('CUDA preflight required')
    settings=audit.verify_campaign(root);results={}
    for name in e.MODELS:
        c=settings['models'][name];model,criterion,opt,scheduler,scaler=e.components(c,name)
        data=e.dataset(root,name,'train',True);data.set_epoch(1)
        indices=([0,4,5] if name=='segrefiner' else [0,1,4,5])[:c['batch_size']]
        if 4 not in indices:raise ValueError('Preflight must contain both coarse sources')
        loader=DataLoader(Subset(data,indices),batch_size=c['batch_size'],num_workers=0,generator=torch.Generator().manual_seed(c['seed']))
        if name=='cascade':
            head=model.final_21.weight;layer=model.feats.conv1.weight;extra=lambda:layer[:,[3,4,5,6,7,8,9]]
        else:
            head=next(p for k,p in model.denoise_model.named_parameters() if k.startswith('out.') and p.ndim>=2)
            layer=model.denoise_model.input_blocks[0][0].extra_weight;extra=lambda:layer
        old_head=head.detach().clone();old_extra=extra().detach().clone();torch.cuda.reset_peak_memory_stats();started=time.monotonic()
        if name=='cascade':optimization,_=e.cascade_epoch(model,loader,opt,scaler,criterion,c,NullBatchWriter(),0)
        else:optimization,_=e.segrefiner_epoch(model,loader,opt,scaler,criterion,c,1,NullBatchWriter(),0)
        torch.cuda.synchronize();seconds=time.monotonic()-started
        val=e.dataset(root,name,'val');val.rows=val.rows[:1];val.patch_ids=val.patch_ids[:1]
        metric=e.assess(name,model,val,criterion,c)
        results[name]=dict(finite=bool(all(torch.isfinite(p).all() for p in model.parameters())),warm_start_verified=True,
            head_update_l1=float((head-old_head).detach().abs().sum()),extra_band_updates=(extra()-old_extra).detach().abs().sum((0,2,3)).cpu().tolist(),
            sources=[data.native(i)['metadata']['mixture_source'] for i in indices],optimization=optimization,batch_seconds=seconds,
            validation_patch_seconds=metric['seconds'],peak_memory_gib=torch.cuda.max_memory_allocated()/2**30)
        del model,criterion,opt,scheduler,scaler,loader,head,layer,old_head,old_extra,extra
        torch.cuda.empty_cache()
    proof=dict(valid=True,models=results,source_sha256=digest(root/'source_provenance.json'))
    validate_preflight(root,proof);save_json(root/'gpu_preflight.json',proof);print('GPU PREFLIGHT',proof,flush=True)


def report(root):
    trainings=e.require_both(root);results={name:e.verify_test(root,name) for name in e.MODELS}
    result=dict(status='completed',trainings=trainings,tests=results,indirect_test_fold_dependency=True,independent_outer_test=False,completed_at=now())
    save_json(root/'summary.json',result)
    lines=['# Ajuste U-Net2D OOF: 80% reais e 20% sintéticas fortes','',
        'Dez bandas; treino1–3/val4/test5. O dataset OOF existente foi reutilizado por instrução explícita do usuário. Seus produtores têm dependência indireta do fold5; estes resultados não representam um teste externo completamente independente.','',
        '| Modelo | Melhor época do ajuste | IoU (%) | Boundary IoU (%) | Precisão (%) | Recall (%) | AP50 próprio (%) | AR50 (%) | AP50 confiança U-Net2D (%) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    base=results['cascade']['metrics']['coarse'];vals=[100*base[k] for k in ['iou','boundary_iou','precision','recall','ap','ar']]+[100*base['ap']]
    lines.append('| U-Net2D original | — | '+' | '.join(f'{v:.3f}' for v in vals)+' |')
    for name,r in results.items():
        m=r['metrics']['refined'];vals=[100*m[k] for k in ['iou','boundary_iou','precision','recall','ap','ar']]+[100*r['auxiliary_ap50_unet2d']]
        lines.append(f'| {name} | {r["checkpoint_epoch"]} | '+' | '.join(f'{v:.3f}' for v in vals)+' |')
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    audit.seal_outputs(root,root,extras=['summary.json','README.md'])
    return result


def verify(root):
    audit.verify_campaign(root)
    if (root/'gpu_preflight.json').exists():validate_preflight(root)
    for name in e.MODELS:
        if (root/f'training/{name}/completion.json').exists():e.verify_training(root,name)
        if (root/f'test/{name}/completion.json').exists():e.verify_test(root,name)
    if (root/'completion.json').exists():audit.verify_seal(root,root)
    if (root/'pipeline_status.json').exists():
        cert=dict(preflight='gpu_preflight.json',cascade='training/cascade/completion.json',segrefiner='training/segrefiner/completion.json',
                  test_cascade='test/cascade/completion.json',test_segrefiner='test/segrefiner/completion.json',report='completion.json')
        for job in audit.read(root/'pipeline_status.json')['jobs']:
            if job['status']=='completed' and not (root/cert[job['name']]).exists():raise ValueError('Completed stage lost its seal')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','verify','run','preflight','cascade','segrefiner','test_cascade','test_segrefiner','report'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--config',type=Path)
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if args.config is None:parser.error('--config required')
        prepare(root,audit.read(args.config));return
    script=root/'code/scripts/run_unet_mixed_refiners.py'
    if Path(__file__).resolve()!=script.resolve():os.execv(sys.executable,[sys.executable,'-u',str(script),args.mode,'--root',str(root)])
    verify(root)
    if args.mode=='verify':return
    from scripts.run_hrnet import exclusive_lock
    if args.mode=='run':
        from scripts.run_temporal_median_experiment import run_stages
        with exclusive_lock(root/'controller.lock'):run_stages(root,audit.read(root/'queue.json'))
        return
    with exclusive_lock(root/'gpu_execution.lock'):
        if args.mode=='preflight':preflight(root);return
        validate_preflight(root)
        if args.mode in e.MODELS:e.train(root,args.mode)
        elif args.mode.startswith('test_'):e.test(root,args.mode[5:])
        elif args.mode=='report':report(root)

if __name__=='__main__':main()
