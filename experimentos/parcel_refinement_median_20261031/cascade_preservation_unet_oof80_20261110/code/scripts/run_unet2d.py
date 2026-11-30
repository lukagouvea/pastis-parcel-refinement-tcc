#!/usr/bin/env python3
"""Immutable five-producer U-Net2D parcel campaign and audited OOF export."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from parcel_hrnet.engine import save_json,save_checkpoint,digest,datasets_for,make_loader
from parcel_hrnet.data import FOLDS
from scripts.run_hrnet import exclusive_lock,verify_sources,verify_inputs,now


def read(path):return json.loads(Path(path).read_text())


def validate_config(c):
    exact=dict(model='unet2d',num_classes=3,base_width=32,folds=[1,2,3,4,5],epochs=100,batch_size=4,eval_batch_size=4,
        learning_rate=.001,auxiliary_weight=0.,seed=1,num_workers=2,cpu_threads=4,precision='bf16',device='cuda',
        temporal_mode='median',timestamp_index=None,epoch_logging=True,log_batches=False,max_samples=None)
    if any(c.get(k)!=v for k,v in exact.items()):raise ValueError('Production U-Net2D must preserve the specified median HRNet protocol')


def prepare(campaign,c):
    validate_config(c);campaign=Path(campaign)
    if (campaign/'source_provenance.json').exists():
        if read(campaign/'config.json')!=c:raise ValueError('Campaign configuration differs')
        verify_sources(campaign);verify_inputs(campaign);return
    if campaign.exists() and any(campaign.iterdir()):raise ValueError('New campaign destination must be empty')
    source=Path(c['source_cache']);manifest=read(source/'manifest.json')
    if manifest.get('temporal_mode')!='median' or len(manifest['rows'])!=2433:raise ValueError('Full2433-patch median input cache required')
    if len({r['patch_id'] for r in manifest['rows']})!=2433:raise ValueError('Duplicate cache patch IDs')
    if shutil.disk_usage(campaign.parent).free<8*2**30:raise OSError('At least8GiB of free SSD space required')
    campaign.mkdir(parents=True,exist_ok=True)
    for name in ('parcel_unet2d','parcel_hrnet','parcel_segrefiner','parcel_cascade','scripts','tests','configs'):
        shutil.copytree(ROOT/name,campaign/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (campaign/'inputs').symlink_to(source)
    save_json(campaign/'config.json',c)
    save_json(campaign/'input_provenance.json',dict(manifest_sha256=digest(source/'manifest.json'),source_cache=str(source),
        shared_cache=True,contains_only_images_and_targets=True,producer_predictions_used=False))
    model=ROOT/'parcel_unet2d/model.py'
    save_json(campaign/'source_provenance.json',dict(created_at=now(),config_sha256=digest(campaign/'config.json'),
        architecture=dict(file='parcel_unet2d/model.py',sha256=digest(model),origin='pastis-refinement/src/pastis_refinement/unet2d_baseline/model.py',in_channels=10,num_classes=3,base_width=32),
        files={str(p.relative_to(campaign/'code')):digest(p) for p in (campaign/'code').rglob('*') if p.is_file()}))
    verify_sources(campaign);verify_inputs(campaign)
    save_json(campaign/'prepared.json',dict(model='unet2d',patches=2433,folds=FOLDS,epochs_per_producer=100,
        output_classes=dict(background=0,parcel=1,margin=2),void=19,normalization='training patches only,per producer',
        input_cache_shared=True,coarse_predictions_used_for_training=False,epoch_curves=True,
        auxiliary_head=False,future_refiner=c.get('refiner_reference'),created_at=now()))
    print('PREPARED',campaign,'five100-epoch producers,2433 held-out outputs requested',flush=True)


def validate_oof_arrays(mask,classes,p,target_shape):
    if (mask.shape!=tuple(target_shape) or classes.shape!=mask.shape or not np.isin(classes,[0,1,2]).all()
            or not np.array_equal(mask,classes==1) or p.shape!=(3,*mask.shape) or not np.isfinite(p).all()
            or (p<0).any() or (p>1).any() or not np.allclose(p.sum(0),1.,atol=1e-5,rtol=0)):
        raise ValueError('Invalid coarse shape/collapse/probabilities')
    chosen=np.take_along_axis(p,classes.astype(np.int64)[None],axis=0)[0]
    # Original classes are argmax(logits), not recomputed from rounded softmax.
    # Preserve exact/roundoff ties, but reject a class with lower confidence.
    if np.any(chosen+np.finfo(np.float32).eps<p.max(0)):
        raise ValueError('Coarse classes disagree with probability maxima')


def audit_oof(campaign,c):
    campaign=Path(campaign);out=campaign/'coarse/official_out_of_fold';expected={}
    for fold in c['folds']:
        data,split=datasets_for(campaign,c,fold,c.get('max_samples'))
        best=campaign/'training'/f'fold_{fold}'/'best_checkpoint.pt';report=read(campaign/'test'/f'fold_{fold}'/'metrics.json')
        sha=digest(best);summary=read(campaign/'training'/f'fold_{fold}'/'summary.json')
        if report['best_epoch']!=summary['best_epoch'] or summary['checkpoint_sha256']!=sha:raise ValueError('Selected epoch/weights changed')
        if report['checkpoint_sha256']!=sha:raise ValueError('Test no longer matches selected checkpoint')
        for row in data['test'].rows:
            if row['patch_id'] in expected:raise ValueError('Duplicate held-out producer')
            expected[row['patch_id']]=(fold,row,sha,split,report['best_epoch'])
    ids=set(expected)
    for kind,ext in (('metadata','json'),('masks','npy'),('classes','npy'),('probabilities','npy')):
        if {int(p.stem) for p in (out/kind).glob('*.'+ext)}!=ids:raise ValueError('Incomplete or extra OOF outputs: '+kind)
    for pid,(fold,row,sha,split,selected_epoch) in expected.items():
        meta=read(out/f'metadata/{pid}.json')
        if (meta.get('model')!='unet2d' or meta['patch_id']!=pid or meta['geographic_fold']!=row['fold'] or meta['producer_fold']!=fold
                or meta['epoch']!=selected_epoch or meta['folds']!=FOLDS[fold] or row['fold'] not in FOLDS[fold]['test']
                or row['fold'] in FOLDS[fold]['train']+FOLDS[fold]['val'] or meta['checkpoint_sha256']!=sha
                or meta['normalization']!=split['normalization'] or meta['temporal_mode']!='median'
                or meta['source_dates']!=row['dates'] or meta['source_provenance_sha256']!=digest(campaign/'source_provenance.json')):
            raise ValueError('Invalid OOF producer provenance')
        for kind in ('masks','classes','probabilities'):
            if digest(out/kind/f'{pid}.npy')!=meta['artifacts_sha256'][kind]:raise ValueError('Corrupt OOF output')
        mask=np.load(out/f'masks/{pid}.npy',allow_pickle=False);classes=np.load(out/f'classes/{pid}.npy',allow_pickle=False)
        p=np.load(out/f'probabilities/{pid}.npy',allow_pickle=False)
        target_shape=np.load(campaign/f'inputs/targets/{pid}.npy',mmap_mode='r',allow_pickle=False).shape
        validate_oof_arrays(mask,classes,p,target_shape)
    proof=dict(valid=True,model='unet2d',patches=len(ids),producers=c['folds'],completed_at=now(),
               source_provenance_sha256=digest(campaign/'source_provenance.json'))
    save_json(campaign/'coarse/provenance_audit.json',proof)
    return proof


def aggregate(campaign,c,final=False):
    reports=[read(campaign/'test'/f'fold_{f}'/'metrics.json') for f in c['folds'] if (campaign/'test'/f'fold_{f}'/'metrics.json').exists()]
    result=dict(model='unet2d',completed_folds=[r['fold'] for r in reports],requested_folds=c['folds'],folds=reports,updated_at=now())
    if reports:
        result['macro_fold_metrics']={k:dict(mean=float(np.mean([r['metrics'][k] for r in reports])),
            std_sample=float(np.std([r['metrics'][k] for r in reports],ddof=1)) if len(reports)>1 else None)
            for k in ('iou','gtc','precision','recall','ap','ar')}
    if final:result['oof_audit']=audit_oof(campaign,c)
    save_json(campaign/'results.json',result)


def run_queue(campaign,c):
    verify_sources(campaign);verify_inputs(campaign);(campaign/'logs').mkdir(exist_ok=True)
    with exclusive_lock(campaign/'queue.lock') as lock:
        previous=read(campaign/'queue_status.json') if (campaign/'queue_status.json').exists() else {}
        jobs=previous.get('jobs',[dict(fold=f,status='queued') for f in c['folds']])
        if [j['fold'] for j in jobs]!=c['folds']:raise ValueError('Cannot change producer order')
        status=dict(status='running',started_at=previous.get('started_at',now()),pid=os.getpid(),jobs=jobs);child=None
        def interrupted(*args):raise KeyboardInterrupt('Queue interrupted')
        signal.signal(signal.SIGTERM,interrupted)
        try:
            for job in jobs:
                fold=job['fold'];job.update(status='running',started_at=now());status.update(current_fold=fold,updated_at=now())
                save_json(campaign/'queue_status.json',status)
                with (campaign/'logs'/f'fold_{fold}.log').open('a',buffering=1) as stream:
                    child=subprocess.Popen([sys.executable,'-u',str(campaign/'code/scripts/run_unet2d.py'),'fold','--campaign',str(campaign),'--fold',str(fold)],
                        stdout=stream,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),),env={**os.environ,'TF_CPP_MIN_LOG_LEVEL':'3','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1'})
                    code=child.wait()
                    if code:raise RuntimeError(f'U-Net2D producer{fold} exited{code}')
                    child=None
                job.update(status='completed',completed_at=now());aggregate(campaign,c);save_json(campaign/'queue_status.json',status)
            aggregate(campaign,c,True);status.update(status='completed',completed_at=now())
        except BaseException as exc:
            if child is not None and child.poll() is None:
                child.terminate()
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:child.kill();child.wait()
            status.update(status='failed',error=repr(exc),failed_at=now())
            for job in jobs:
                if job['status']=='running':job['status']='failed'
            raise
        finally:save_json(campaign/'queue_status.json',status)


def benchmark(campaign,c):
    import torch
    from parcel_unet2d.engine import setup,make_model,run_epoch
    setup(c);datasets,_=datasets_for(campaign,c,1,64);model=make_model(c).to(c['device']);optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'])
    torch.cuda.reset_peak_memory_stats();before=model.head.weight.detach().clone();measurements=[]
    for epoch in (1,2):
        measurements.append(run_epoch(model,make_loader(datasets['train'],c,True,torch.Generator().manual_seed(epoch)),c,optimizer=optimizer,epoch=epoch)[0])
    train_eval=run_epoch(model,make_loader(datasets['train'],c,False,torch.Generator()),c)[0]
    val=run_epoch(model,make_loader(datasets['val'],c,False,torch.Generator()),c)[0]
    if not torch.isfinite(model.head.weight).all() or torch.equal(before,model.head.weight):raise ValueError('GPU preflight did not learn')
    if not all(torch.isfinite(p).all() for p in model.parameters()):raise ValueError('Nonfinite U-Net parameters')
    path=campaign/f'benchmark_checkpoint_{os.getpid()}.pt';start=time.monotonic();save_checkpoint(path,dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict()))
    checkpoint_seconds=time.monotonic()-start;path.unlink();epoch_seconds={};total=0.
    for fold in c['folds']:
        full,_=datasets_for(campaign,c,fold)
        seconds=len(full['train'])*(measurements[-1]['seconds']+train_eval['seconds'])/64+len(full['val'])*val['seconds']/64+checkpoint_seconds*1.5
        epoch_seconds[str(fold)]=seconds;total+=seconds*c['epochs']+len(full['test'])*val['seconds']/64
    report=dict(valid=True,smoke_only=True,model='unet2d',num_parameters=sum(p.numel() for p in model.parameters()),
        peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,head_update_l1=float((model.head.weight-before).abs().sum()),
        optimizer='Adam',main_ce_only=True,measurements=measurements,train_evaluation=train_eval,validation=val,
        checkpoint_seconds=checkpoint_seconds,estimated_epoch_seconds=epoch_seconds,estimated_total_seconds=total,
        estimate_range_seconds=[total*.8,total*1.4],production_weights_reused=False,
        source_provenance_sha256=digest(campaign/'source_provenance.json'),created_at=now())
    save_json(campaign/'benchmark.json',report);print('BENCHMARK',dict(total_hours=total/3600,epoch_seconds=epoch_seconds,peak_memory_gib=report['peak_memory_gib']),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('prepare','benchmark','run','fold','verify','aggregate'))
    parser.add_argument('--campaign',type=Path,required=True);parser.add_argument('--config',type=Path);parser.add_argument('--fold',type=int)
    args=parser.parse_args();campaign=args.campaign.resolve()
    if args.mode=='prepare':
        if args.config is None:parser.error('--config required')
        prepare(campaign,read(args.config));return
    frozen=campaign/'code/scripts/run_unet2d.py'
    if Path(__file__).resolve()!=frozen:
        os.execv(sys.executable,[sys.executable,'-u',str(frozen),args.mode,'--campaign',str(campaign),*(['--fold',str(args.fold)] if args.fold is not None else [])])
    c=read(campaign/'config.json');validate_config(c);verify_sources(campaign);verify_inputs(campaign)
    if args.mode=='verify':
        if (campaign/'coarse/provenance_audit.json').exists():audit_oof(campaign,c)
    elif args.mode=='benchmark':
        with exclusive_lock(campaign/'gpu_execution.lock'):benchmark(campaign,c)
    elif args.mode=='run':
        proof=read(campaign/'benchmark.json')
        if not proof['valid'] or proof['source_provenance_sha256']!=digest(campaign/'source_provenance.json'):raise ValueError('GPU preflight required')
        run_queue(campaign,c)
    elif args.mode=='aggregate':aggregate(campaign,c,True)
    elif args.mode=='fold':
        if args.fold not in c['folds']:raise ValueError('Unrequested producer')
        from parcel_unet2d.engine import train_fold,evaluate_fold
        with exclusive_lock(campaign/'training'/f'fold_{args.fold}'/'fold.lock'):
            train_fold(campaign,c,args.fold);gc.collect()
            import torch
            torch.cuda.empty_cache();evaluate_fold(campaign,c,args.fold)


if __name__=='__main__':main()
