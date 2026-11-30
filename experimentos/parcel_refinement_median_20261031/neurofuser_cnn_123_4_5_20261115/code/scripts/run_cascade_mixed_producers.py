#!/usr/bin/env python3
"""Cascade with random HRNet/U-Net2D OOF, optionally mixed with 20% synthetic."""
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
from parcel_mixed import producer_campaign as audit
from parcel_mixed import producer_training as e
from parcel_mixed.producers import PRODUCERS,producer_for
from parcel_cascade.folds import fold_spec


def now():return datetime.now(timezone.utc).isoformat()


def initialization_settings(request):
    mode=request.get('initialization','synthetic')
    if mode=='upstream':
        reference=Path(request['baseline_reference'])
        c=audit.read(reference/'config.json')['training'].copy()
        if digest(c['initial_checkpoint'])!=request['initial_checkpoint_sha256']:
            raise ValueError('Original upstream checkpoint changed')
        c.update(initialization='upstream',warm_start=None)
        return c,dict(initialization=mode,synthetic_pretraining_used=False,synthetic_epoch=None,
            warm_sha256=None,synthetic_source_completion_sha256=None,
            reference_config_sha256=digest(reference/'config.json'))
    if mode!='synthetic':
        raise ValueError('Unknown initialization')
    from parcel_cascade.agnostic import verify_training
    source=Path(request['cascade_source']);selected=verify_training(source);run=source/'training'
    source_config=audit.read(run/'config.json')
    split_id=request.get('split_id',1)
    if (selected['completed_epoch']!=60 or source_config.get('split_id',1)!=split_id
            or (split_id==1 and selected['best_epoch']!=43)):
        raise ValueError('Original selected synthetic epoch43 required')
    c=source_config
    c.update(initialization='synthetic',warm_start=str(run/'best_model.pth'))
    sha=digest(c['warm_start'])
    if sha!=selected['best_checkpoint_sha256']:
        raise ValueError('Warm start identity changed')
    return c,dict(initialization=mode,synthetic_pretraining_used=True,synthetic_epoch=selected['best_epoch'],
        warm_sha256=sha,synthetic_source_completion_sha256=digest(run/'completion.json'))


def producer_checkpoint_hash(cache, fold, producer):
    run = Path(cache) / f'training/fold_{fold}'
    summary = audit.read(run / 'summary.json')
    if summary['fold'] != fold:
        raise ValueError('Producer checkpoint summary has the wrong fold')
    sha = digest(run / 'best_checkpoint.pt')
    recorded_sha = summary.get('checkpoint_sha256')
    if producer == 'hrnet' and recorded_sha is None:
        # The original HRNet summary has no digest. All exported patches
        # must still match this digest in the OOF metadata audit below.
        return sha
    if recorded_sha != sha:
        raise ValueError('Producer checkpoint changed: ' + producer)
    return sha


def pin_inputs(cache,row,source_row,meta,open_arrays):
    """Pin expected test hashes from existing records, without reading test arrays."""
    cache=Path(cache);pid=row['patch_id'];base='coarse/official_out_of_fold'
    files={f'{base}/metadata/{pid}.json':digest(cache/f'{base}/metadata/{pid}.json')}
    for kind,key in [('images','image_sha256'),('targets','target_sha256')]:
        files[f'inputs/{kind}/{pid}.npy']=source_row[key]
    for kind in ['masks','classes','probabilities']:files[f'{base}/{kind}/{pid}.npy']=meta['artifacts_sha256'][kind]
    if open_arrays:
        for rel,sha in files.items():
            if digest(cache/rel)!=sha:raise ValueError('Original cached array changed: '+rel)
        from scripts.evaluate_segrefiner_hrnet import validate_arrays
        image=np.load(cache/f'inputs/images/{pid}.npy',allow_pickle=False)
        target=np.load(cache/f'inputs/targets/{pid}.npy',allow_pickle=False)
        mask=np.load(cache/f'{base}/masks/{pid}.npy',allow_pickle=False)
        classes=np.load(cache/f'{base}/classes/{pid}.npy',allow_pickle=False)
        probabilities=np.load(cache/f'{base}/probabilities/{pid}.npy',allow_pickle=False)
        validate_arrays(image,target,mask,classes,probabilities)
        if not np.array_equal(classes,probabilities.argmax(0)):raise ValueError('Producer classes/probabilities mismatch')
    return files


def prepare(root,request):
    if (root/'source_provenance.json').exists():
        if audit.read(root/'config.json')['request']!=request:raise ValueError('Prepared request differs')
        verify(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('Destination must be empty')
    if (set(request['producers'])!=set(PRODUCERS) or request['epochs']!=30 or request['patience']!=6
            or request['learning_rate']!=2.25e-5 or request.get('existing_oof_authorized') is not True
            or request.get('loss','bce') not in ('bce','gdl','bce_edge')
            or type(request.get('real_only',False)) is not bool):
        raise ValueError('Predeclared existing-OOF dual-producer protocol required')
    from parcel_cascade.agnostic import validate_splits
    split_id=request.get('split_id',1);folds=fold_spec(split_id)
    c,initialization=initialization_settings(request)
    real_only=request.get('real_only',False)
    ratio=dict(real=1.,synthetic_strong=0.) if real_only else dict(real=.8,synthetic_strong=.2)
    roots={k:Path(v) for k,v in request['producers'].items()};manifests={};sources={};checkpoints={}
    for name,cache in roots.items():
        up=audit.read(cache/'coarse/provenance_audit.json');manifest=audit.read(cache/'inputs/manifest.json')
        if (not up['valid'] or up['patches']!=2433 or manifest['temporal_mode']!='median'
                or audit.read(cache/'queue_status.json')['status']!='completed'):
            raise ValueError('Completed original temporal-median OOF dataset required: '+name)
        manifests[name]={r['patch_id']:r for r in manifest['rows']};sources[name]=digest(cache/'source_provenance.json')
        if len(manifests[name])!=2433:raise ValueError('Duplicate/missing patch IDs')
        checkpoints[name]={}
        for fold in range(1,6):
            checkpoints[name][fold] = producer_checkpoint_hash(cache, fold, name)
    if set(manifests['hrnet'])!=set(manifests['unet2d']):raise ValueError('Producer patch inventories differ')
    rows=list(manifests['unet2d'].values())
    splits={key:[{k:r[k] for k in ['patch_id','fold','dates']} for r in rows if r['fold'] in allowed]
        for key,allowed in folds.items()}
    validate_splits(splits,split_id)
    if sum(len(v) for v in splits.values())!=2433:raise ValueError('Complete PASTIS split required')
    inputs={p:{} for p in PRODUCERS};test_inputs={p:{} for p in PRODUCERS};exposures={p:{} for p in PRODUCERS}
    for split in ['train','val','test']:
        for i,row in enumerate(splits[split]):
            pid=row['patch_id'];a,b=[manifests[p][pid] for p in PRODUCERS]
            if any(a[k]!=b[k] for k in ['fold','dates','image_sha256','target_sha256']):raise ValueError('Shared image/GT manifest mismatch')
            for name in PRODUCERS:
                cache=roots[name];meta=audit.read(cache/f'coarse/official_out_of_fold/metadata/{pid}.json')
                exposed=audit.audit_metadata(name,row,meta,sources[name],checkpoints[name],test_fold=folds['test'][0])
                proof=pin_inputs(cache,row,manifests[name][pid],meta,open_arrays=split!='test')
                (test_inputs if split=='test' else inputs)[name].update(proof)
                if split!='test':
                    for key,value in exposed.items():exposures[name][key]=exposures[name].get(key,0)+int(value)
            if (i+1)%250==0:print(f'AUDITED {split} {i+1}/{len(splits[split])}',flush=True)
    if shutil.disk_usage(root.parent).free<15*2**30:raise OSError('At least 15 GiB free required')
    c.pop('epoch_logging',None)
    c.update(coarse_run=str(roots['unet2d']),producers=request['producers'],split_id=split_id,
        name=('cascade_hrnet_unet_oof100_' if real_only else 'cascade_hrnet_unet_oof80_strong20_')+request.get('loss','bce')+'_'+initialization['initialization'],loss=request.get('loss','bce'),
        epochs=30,patience=6,min_delta=1e-4,learning_rate=2.25e-5,
        weight_decay=1e-4,batch_size=4,seed=42,grad_clip=1.,amp=True,training_source='mixed_producer_oof',
        selection_source='mean_geometry_both_producers_fold'+str(folds['val'][0]),validation_source='both_real_oof',image_channels=10,
        temporal_mode='median',synthetic_generator='aggressive_compositions_v1',synthetic_repeats=0 if real_only else 1,
        synthetic_identity_probability=0.,presentations_per_patch=5,early_stopping=True,
        real_only=real_only,mixed_coarse_ratio=ratio,conditional_real_producer_probability=dict(hrnet=.5,unet2d=.5),
        synthetic_policy=dict(iou_band=[.2,.55],empty_fp_band=[.15,.4],max_attempts=32,strength_range=[.55,1.]))
    root.mkdir(parents=True,exist_ok=True)
    settings=dict(request=request,training=c,producers=request['producers'],existing_oof_authorized=True,
        indirect_test_fold_dependency=True,independent_outer_test=False,selection_metric='mean_geometry_both_producers',
        mixture_ratio=ratio)
    save_json(root/'config.json',settings);save_json(root/'split_manifest.json',splits)
    save_json(root/'input_provenance.json',dict(producers=inputs));save_json(root/'test_input_provenance.json',dict(producers=test_inputs,arrays_opened=False))
    save_json(root/'oof_provenance.json',dict(user_instruction='Reuse existing OOF; do not regenerate producers',
        source_sha256=sources,producer_checkpoints_sha256=checkpoints,train_val_exposures=exposures,
        indirect_test_fold_dependency=True,independent_outer_test=False))
    for name in ['parcel_mixed','parcel_cascade','parcel_segrefiner','parcel_hrnet','parcel_unet2d','scripts','tests','configs']:
        shutil.copytree(ROOT/name,root/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    script=root/'code/scripts/run_cascade_mixed_producers.py'
    queue=[dict(name=mode,command=[sys.executable,'-u',str(script),mode,'--root',str(root)])
        for mode in ['preflight','train','test_hrnet','test_unet2d','report']]
    save_json(root/'queue.json',queue)
    files={str(p.relative_to(root)):digest(p) for p in (root/'code').rglob('*') if p.is_file()}
    for name in ['config.json','split_manifest.json','input_provenance.json','test_input_provenance.json','oof_provenance.json','queue.json']:files[name]=digest(root/name)
    save_json(root/'source_provenance.json',dict(files=files,initial_sha256=digest(c['initial_checkpoint']),
        warm_sha256=initialization['warm_sha256'],initialization=initialization,
        synthetic_source_completion_sha256=initialization['synthetic_source_completion_sha256'],created_at=now()))
    ntrain=len(splits['train'])
    save_json(root/'prepared.json',dict(counts={k:len(v) for k,v in splits.items()},samples_per_epoch=ntrain*5,
        source_counts_per_epoch=dict(real=ntrain*(5 if real_only else 4),synthetic_strong=0 if real_only else ntrain),conditional_producer_probability=dict(hrnet=.5,unet2d=.5),
        maximum_epochs=30,patience=6,warm_start_synthetic_epoch=initialization['synthetic_epoch'],
        initialization=initialization['initialization'],synthetic_pretraining_used=initialization['synthetic_pretraining_used'],
        existing_oof_reused=True,new_producers_trained=False,
        test_evaluated=False,indirect_test_fold_dependency=True,independent_outer_test=False))
    verify(root);print('PREPARED',audit.read(root/'prepared.json'),flush=True)


def validate_preflight(root,p=None):
    p=audit.read(root/'gpu_preflight.json') if p is None else p
    c=audit.read(root/'config.json')['training']
    mode=c.get('initialization','synthetic')
    if (p.get('valid') is not True or p['source_sha256']!=digest(root/'source_provenance.json')
            or p.get('finite') is not True or p.get('warm_start_verified') is not (c.get('warm_start') is not None)
            or p.get('initialization','synthetic')!=mode
            or not p.get('initialization_verified',mode=='synthetic')
            or (mode=='upstream' and (len(p.get('extra_band_initial_l1',[]))!=7 or any(v!=0 for v in p['extra_band_initial_l1'])))
            or set(p['sources'])!=({'hrnet_oof','unet2d_oof'} if c.get('real_only',False) else {'hrnet_oof','unet2d_oof','synthetic_strong'})
            or p.get('loss','bce')!=c.get('loss','bce')
            or not math.isfinite(p['head_update_l1']) or p['head_update_l1']<=0
            or len(p['extra_band_updates'])!=7 or any(not math.isfinite(v) or v<=0 for v in p['extra_band_updates'])):
        raise ValueError('Finite initialization, head/seven-band updates and declared sources required')


def preflight(root):
    import torch,time
    from torch.utils.data import DataLoader,Subset
    from parcel_mixed.engine import cascade_epoch
    from parcel_mixed.producer_training import components
    from parcel_segrefiner.epoch_logging import NullBatchWriter
    from parcel_mixed.producers import ProducerMixedCascade
    if (root/'gpu_preflight.json').exists():validate_preflight(root);return
    if not torch.cuda.is_available():raise RuntimeError('CUDA preflight required')
    settings=audit.verify_campaign(root);c=settings['training'];model,criterion,opt,_,scaler=components(c,'cascade')
    data=ProducerMixedCascade(settings['producers'],audit.read(root/'split_manifest.json')['train'],c['seed'],real_only=c.get('real_only',False),train_folds=fold_spec(c.get('split_id',1))['train']);data.set_epoch(1)
    real={p:next(5*i+s for i,r in enumerate(data.rows) for s in range(4) if producer_for(c['seed'],1,int(r['patch_id']),s)==p) for p in PRODUCERS}
    indices=[real[p] for p in PRODUCERS]+[4]
    indices.append(next(i for i in range(len(data)) if i not in indices and i%5<4))
    loader=DataLoader(Subset(data,indices),batch_size=4,num_workers=0,generator=torch.Generator().manual_seed(c['seed']))
    head=model.final_21.weight;layer=model.feats.conv1.weight;extra=[3,4,5,6,7,8,9]
    old_head=head.detach().clone();old_extra=layer[:,extra].detach().clone()
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    optimization,_=cascade_epoch(model,loader,opt,scaler,criterion,c,NullBatchWriter(),0)
    torch.cuda.synchronize();seconds=time.monotonic()-started
    validation={}
    for producer in PRODUCERS:
        val=e.real_dataset(root,'val',producer);val.rows=val.rows[:1];val.patch_ids=val.patch_ids[:1]
        validation[producer]=e.diagnostic_evaluate(model,val,e.DiagnosticBCE(c.get('loss','bce')),c,expected_fold=fold_spec(c.get('split_id',1))['val'][0])
    p=dict(valid=True,loss=c.get('loss','bce'),source_sha256=digest(root/'source_provenance.json'),finite=bool(all(torch.isfinite(v).all() for v in model.parameters())),
        initialization=c.get('initialization','synthetic'),initialization_verified=True,
        warm_start_verified=c.get('warm_start') is not None,
        extra_band_initial_l1=old_extra.detach().abs().sum((0,2,3)).cpu().tolist(),
        sources=[r['source'] for r in data.consumed.values()],head_update_l1=float((head-old_head).detach().abs().sum()),
        extra_band_updates=(layer[:,extra]-old_extra).detach().abs().sum((0,2,3)).cpu().tolist(),optimization=optimization,
        batch_seconds=seconds,validation=validation,peak_memory_gib=torch.cuda.max_memory_allocated()/2**30)
    validate_preflight(root,p);save_json(root/'gpu_preflight.json',p);print('GPU PREFLIGHT',p,flush=True)


def report(root):
    training=e.verify_training(root);results={p:e.verify_test(root,p) for p in PRODUCERS}
    settings=audit.read(root/'config.json')
    reference=settings.get('request',{}).get('baseline_reference')
    baseline={p:e.verify_test(Path(reference),p) for p in PRODUCERS} if reference else None
    save_json(root/'summary.json',dict(status='completed',training=training,tests=results,baseline_tests=baseline,
        completed_at=now(),independent_outer_test=False))
    lines=['# Cascade: '+('100% reais HRNet/U-Net2D, sorteio 50/50' if settings['training'].get('real_only',False) else '80% reais HRNet/U-Net2D e 20% sintéticas fortes'),'',
        'Inicialização '+training.get('initialization','synthetic')+'.',
        f'Loss {training.get("loss","bce")}; melhor época: {training["best_epoch"]}; épocas concluídas: {training["completed_epoch"]}. Dez bandas; folds {fold_spec(settings["training"].get("split_id",1))}.',
        'OOF existente reutilizado por solicitação do usuário; há dependência indireta do fold de teste. O teste não é externo completamente independente.','',
        '| Produtor | Máscara | IoU (%) | Boundary IoU (%) | Precisão (%) | Recall (%) | AP50 (%) | AR50 (%) |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for producer,r in results.items():
        for side in ['coarse','refined']:
            values=[100*r['metrics'][side][k] for k in ['iou','boundary_iou','precision','recall','ap','ar']]
            lines.append(f'| {producer} | {side} | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    lines+=['','AP50 refinado usa confiança própria; comparação auxiliar fixa usa confiança do respectivo produtor.','',
        '| Produtor | Pixels alterados | Corrigidos | Erros novos | Saldo | AP50 confiança produtor (%) |',
        '|---|---:|---:|---:|---:|---:|']
    for producer,r in results.items():
        counts=r['metrics']['preservation'];values=[counts[k] for k in ['changed_valid_pixels','fixed_errors','introduced_errors','net_errors_removed']]
        lines.append(f'| {producer} | '+' | '.join(str(v) for v in values)+f' | {100*r["auxiliary_ap50_producer"]:.3f} |')
    if baseline:
        lines+=['','| Coarse | Experimento | IoU (%) | Boundary IoU (%) | Precisão (%) | Recall (%) | AP50 próprio (%) | AR50 (%) |',
                '|---|---|---:|---:|---:|---:|---:|---:|']
        for producer in PRODUCERS:
            labels=('Pré-treino sintético + ajuste 80/20','Pré-treino sintético + ajuste 100% real') if settings['training'].get('real_only',False) else ('Pré-treino sintético','Original Cascade')
            for label,result in [(labels[0],baseline[producer]),(labels[1],results[producer])]:
                values=[100*result['metrics']['refined'][key] for key in ['iou','boundary_iou','precision','recall','ap','ar']]
                lines.append(f'| {producer} | {label} | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    (root/'README.md').write_text('\n'.join(lines)+'\n');audit.seal_outputs(root,root,extras=['summary.json','README.md'])


def verify(root):
    audit.verify_campaign(root)
    if (root/'gpu_preflight.json').exists():validate_preflight(root)
    if (root/'training/completion.json').exists():e.verify_training(root)
    for producer in PRODUCERS:
        if (root/f'test/{producer}/completion.json').exists():e.verify_test(root,producer)
    if (root/'completion.json').exists():audit.verify_seal(root,root)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','verify','run','preflight','train','test_hrnet','test_unet2d','report'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--config',type=Path)
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if args.config is None:parser.error('--config required')
        prepare(root,audit.read(args.config));return
    script=root/'code/scripts/run_cascade_mixed_producers.py'
    if Path(__file__).resolve()!=script.resolve():os.execv(sys.executable,[sys.executable,'-u',str(script),args.mode,'--root',str(root)])
    verify(root)
    from scripts.run_hrnet import exclusive_lock
    if args.mode=='verify':return
    if args.mode=='run':
        from scripts.run_temporal_median_experiment import run_stages
        with exclusive_lock(root/'controller.lock'):run_stages(root,audit.read(root/'queue.json'))
        return
    with exclusive_lock(root/'gpu_execution.lock'):
        if args.mode=='preflight':preflight(root);return
        validate_preflight(root)
        if args.mode=='train':e.train(root)
        elif args.mode.startswith('test_'):e.test(root,args.mode[5:])
        elif args.mode=='report':report(root)


if __name__=='__main__':main()
