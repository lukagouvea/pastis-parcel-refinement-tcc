#!/usr/bin/env python3
"""Queue a CascadePSP synthetic-mask diversity experiment after SegRefiner."""
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def now():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text())


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');temporary.replace(path)


def producer_running(source,state,proc_root='/proc'):
    pid=state.get('pid')
    if type(pid) is not int or pid<=0:return False
    try:command=(Path(proc_root)/str(pid)/'cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:return False
    return (str(Path(source).resolve()).encode() in command and b'run' in command
            and any(arg.endswith(b'/run_segrefiner_synthetic_search.py') for arg in command))


def dependency_ready(source,expected_proof,expected_queue,proc_root='/proc'):
    source=Path(source)
    if digest(source/'source_provenance.json')!=expected_proof or digest(source/'queue.json')!=expected_queue:
        raise ValueError('SegRefiner prerequisite sources/queue changed')
    if not (source/'pipeline_status.json').exists():return False
    queue=read(source/'queue.json');state=read(source/'pipeline_status.json')
    signature=hashlib.sha256(json.dumps(queue,sort_keys=True).encode()).hexdigest()
    if state.get('stages_sha256')!=signature or len(state['jobs'])!=len(queue):raise ValueError('Prerequisite stage sequence mismatch')
    if any(job['name']!=stage['name'] for job,stage in zip(state['jobs'],queue)):raise ValueError('Prerequisite jobs changed')
    if state['status']=='failed':raise RuntimeError('SegRefiner prerequisite failed')
    active=producer_running(source,state,proc_root)
    if state['status']!='completed':
        if state['status']=='running' and not active:raise RuntimeError('SegRefiner controller exited before completion')
        return False
    if any(job['status']!='completed' for job in state['jobs']):raise ValueError('Prerequisite has unfinished jobs')
    if active:return False
    if not (source/'summary.json').exists():raise RuntimeError('SegRefiner exited without final summary')
    summary=read(source/'summary.json')
    expected={row['name'] for row in queue if row['name']!='gpu_preflight'}
    actual={row['candidate']['name'] for row in summary.get('results',[])}
    if (summary.get('partial') is not False or summary.get('test_evaluated') is not False or actual!=expected
            or len(summary['results'])!=len(expected) or any(r.get('test_evaluated') is not False for r in summary['results'])):
        raise ValueError('Invalid SegRefiner completion report')
    return True


def verify(root,inputs=True):
    proof=read(root/'source_provenance.json')
    for relative,expected in proof['files'].items():
        if digest(root/relative)!=expected:raise ValueError('Frozen Cascade synthetic experiment changed: '+relative)
    if inputs:
        c=read(root/'config.json')
        if digest(c['initial_checkpoint'])!=proof['initial_checkpoint_sha256']:raise ValueError('Cascade pretrained weights changed')
        source=read(root/'input_provenance.json')
        for relative,expected in source['files'].items():
            if digest(Path(c['coarse_run'])/relative)!=expected:raise ValueError('Training/validation input changed: '+relative)


def require_dependency(root):
    c=read(root/'config.json')
    if not dependency_ready(c['after_campaign'],c['dependency_source_sha256'],c['dependency_queue_sha256']):
        raise RuntimeError('Wait for SegRefiner completion and controller exit before using the GPU')


def prepare(root,request):
    from parcel_cascade.synthetic import synthetic_candidates
    from parcel_segrefiner.pilot import pilot_split
    from parcel_segrefiner.synthetic_search import validate_splits
    candidates=synthetic_candidates(request)
    if request.get('synthetic_ablation') is not True or request.get('selection_metric')!='ap50_hrnet':raise ValueError('Explicit synthetic/hybrid-score protocol required')
    if type(request['pilot_epochs']) is not int or request['pilot_epochs']<1 or request['pilot_epochs']>5:raise ValueError('Invalid epoch budget')
    if not math.isfinite(request['identity_probability']) or not 0<=request['identity_probability']<=1:raise ValueError('Invalid identity probability')
    if request['training']['device']!='cuda' or request['training']['batch_size']<2:raise ValueError('GPU and batch >=2 required')
    if (root/'source_provenance.json').exists():
        if read(root/'config.json')['request']!=request:raise ValueError('Existing Cascade experiment differs')
        verify(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('Destination must be empty')
    source=Path(request['source_training_run']);base=read(source/'config.json');proof=read(source/'source_provenance.json')
    if digest(source/'config.json')!=proof['config_sha256'] or digest(source/'split_manifest.json')!=proof['split_manifest_sha256']:
        raise ValueError('Reference configuration or splits changed')
    if base['splits']!=dict(train=[1,2,3],val=[4],test=[5]) or base.get('temporal_mode')!='median' or base['max_samples'] is not None:
        raise ValueError('Full median fixed geographic reference required')
    previous=read(source/'input_provenance.json')
    splits=pilot_split(read(source/'split_manifest.json'),request['validation_subset_size'],request['training']['seed']);validate_splits(splits)
    inputs={}
    for row in splits['train']+splits['val_full']:
        pid=row['patch_id']
        for relative in (f'inputs/images/{pid}.npy',f'inputs/targets/{pid}.npy',f'coarse/official_out_of_fold/masks/{pid}.npy',
                         f'coarse/official_out_of_fold/probabilities/{pid}.npy',f'coarse/official_out_of_fold/metadata/{pid}.json'):
            expected=previous['files'][relative]
            if digest(Path(base['coarse_run'])/relative)!=expected:raise ValueError('Reference input changed: '+relative)
            inputs[relative]=expected
    dependency=Path(request['after_campaign'])
    dependency_proof=digest(dependency/'source_provenance.json');dependency_queue=digest(dependency/'queue.json')
    if read(dependency/'source_provenance.json')['files']['queue.json']!=dependency_queue:raise ValueError('SegRefiner dependency queue changed')
    resolved={**request,'request':request,'coarse_run':base['coarse_run'],
              'dependency_source_sha256':dependency_proof,'dependency_queue_sha256':dependency_queue,'smoke_test':False}
    root.mkdir(parents=True,exist_ok=True)
    for name in ('parcel_cascade','parcel_segrefiner','parcel_hrnet','scripts','tests','configs'):
        shutil.copytree(ROOT/name,root/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    save_json(root/'config.json',resolved);save_json(root/'split_manifest.json',splits)
    save_json(root/'input_provenance.json',dict(files=inputs,test_arrays_accessed=False,reference_source_sha256=digest(source/'source_provenance.json')))
    runner=root/'code/scripts/run_cascade_synthetic_counts.py'
    def command(mode,*args):return [sys.executable,'-u',str(runner),mode,'--root',str(root),*args]
    queue=[dict(name='gpu_preflight',command=command('preflight'))]
    queue.extend(dict(name=c['name'],command=command('trial','--candidate',c['name'])) for c in candidates)
    save_json(root/'queue.json',queue)
    files={str(path.relative_to(root)):digest(path) for path in (root/'code').rglob('*') if path.is_file()}
    for name in ('config.json','split_manifest.json','input_provenance.json','queue.json'):files[name]=digest(root/name)
    save_json(root/'source_provenance.json',dict(files=files,initial_checkpoint_sha256=digest(request['initial_checkpoint']),created_at=now()))
    samples=len(splits['train'])*request['exposures_per_patch']
    save_json(root/'prepared.json',dict(candidates=candidates,epochs=request['pilot_epochs'],training_samples_per_epoch=samples,
              batches_per_epoch=math.ceil(samples/request['training']['batch_size']),validation_patches=len(splits['val_full']),test_evaluated=False))
    print(f'Prepared {len(candidates)} Cascade candidates, {samples} examples/epoch each; waiting for SegRefiner',flush=True)


def validate_preflight(root,certificate=None):
    from parcel_cascade.synthetic import synthetic_candidates
    c=read(root/'config.json');p=read(root/'gpu_preflight.json') if certificate is None else certificate
    if (p.get('valid') is not True or p.get('source_provenance_sha256')!=digest(root/'source_provenance.json')
            or p.get('initial_checkpoint_sha256')!=digest(c['initial_checkpoint']) or p.get('candidates')!=synthetic_candidates(c)
            or p.get('rgb_ten_band_equivalent') is not True or set(p.get('results',{}))!={'rgb','10bands'}):
        raise ValueError('GPU preflight does not match this experiment')
    for mode,row in p['results'].items():
        update=row.get('parameter_update_l1',0.)
        if row.get('finite') is not True or not math.isfinite(update) or update<=0:raise ValueError('Preflight must verify finite updates')
        if mode=='10bands' and (len(row['extra_band_updates'])!=7 or any(not math.isfinite(x) or x<=0 for x in row['extra_band_updates'])):
            raise ValueError('All seven extra bands must update')


def publish_preflight(root,certificate):
    validate_preflight(root,certificate)
    save_json(root/'gpu_preflight.json',certificate)


def preflight(root):
    import gc
    import numpy as np
    import torch
    from torch.utils.data import DataLoader,Subset
    from torch.utils.tensorboard import SummaryWriter
    from parcel_cascade.synthetic import BalancedCoarseDataset,synthetic_candidates
    from parcel_cascade.data import CascadeDataset
    from parcel_cascade.engine import evaluate,seed
    from parcel_cascade.model import build_model
    from parcel_cascade.losses import CascadeLoss,OUTPUT_NAMES
    if (root/'gpu_preflight.json').exists() and read(root/'gpu_preflight.json').get('valid') is True:
        validate_preflight(root);return
    if not torch.cuda.is_available():raise RuntimeError('CUDA preflight required')
    settings=read(root/'config.json');c=settings['training'];splits=read(root/'split_manifest.json')
    torch.set_num_threads(c['cpu_threads']);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=[r for r in splits['train'] if r['coarse_area']>=512][:c['batch_size']]
    if len(rows)!=c['batch_size']:raise ValueError('Distinct training patches required')
    report=dict(valid=False,source_provenance_sha256=digest(root/'source_provenance.json'),
                initial_checkpoint_sha256=digest(settings['initial_checkpoint']),candidates=synthetic_candidates(settings),
                results={},rgb_ten_band_equivalent=False,test_evaluated=False,train_patch_ids=[r['patch_id'] for r in rows])
    reference=None
    for mode in settings['inputs']:
        seed(c['seed']);model=build_model(settings['initial_checkpoint'],mode,'cuda');seed(c['seed'])
        data=BalancedCoarseDataset(settings['coarse_run'],rows,mode,max(settings['coarse_counts']),settings['exposures_per_patch'],
                                   seed=c['seed'],identity_probability=settings['identity_probability']);data.set_epoch(1)
        loader=DataLoader(Subset(data,[i*settings['exposures_per_patch'] for i in range(len(rows))]),batch_size=c['batch_size'])
        batch=next(iter(loader));report['actual_batch_patch_ids']=batch['patch_id'].tolist()
        if report['actual_batch_patch_ids']!=report['train_patch_ids']:raise ValueError('GPU preflight patch coverage mismatch')
        batch={k:v.cuda() for k,v in batch.items() if isinstance(v,torch.Tensor)}
        model.eval()
        with torch.inference_mode():initial={key:value.cpu().clone() for key,value in model(batch['image'][:1],batch['coarse_mask'][:1]).items() if key in OUTPUT_NAMES}
        if reference is None:reference=initial
        else:
            for key in OUTPUT_NAMES:torch.testing.assert_close(initial[key],reference[key],atol=3e-5,rtol=3e-5)
            report['rgb_ten_band_equivalent']=True
        optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
        scaler=torch.amp.GradScaler('cuda',enabled=c['amp'],init_scale=1024.)
        criterion=CascadeLoss('bce').cuda();optimizer.zero_grad(set_to_none=True);model.train()
        before=model.final_21.weight.detach().clone()
        extra=model.feats.conv1.weight[:,3:10].detach().clone() if mode=='10bands' else None
        torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        with torch.autocast('cuda',enabled=c['amp']):outputs=model(batch['image'],batch['coarse_mask'])
        loss,parts=criterion(outputs,batch['target'],batch['valid_mask'])
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite synthetic Cascade GPU loss')
        scaler.scale(loss).backward();scaler.unscale_(optimizer)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),c['grad_clip'])
        if not torch.isfinite(norm):raise FloatingPointError('Nonfinite synthetic Cascade GPU gradients')
        scaler.step(optimizer);scaler.update();torch.cuda.synchronize()
        result=dict(finite=True,loss=float(loss.detach()),gradient_norm=float(norm),parameter_update_l1=(model.final_21.weight-before).detach().abs().sum().item(),
                    extra_band_updates=[] if extra is None else (model.feats.conv1.weight[:,3:10]-extra).detach().abs().sum((0,2,3)).cpu().tolist(),
                    peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,step_seconds=time.monotonic()-start)
        val=CascadeDataset(settings.get('validation_coarse_run',settings['coarse_run']),splits['val_subset'][:1],mode,input_run=settings['coarse_run'])
        with SummaryWriter(str(root/'tensorboard/preflight'/mode)) as writer:evaluate(model,val,criterion,c,writer,0)
        report['results'][mode]=result;save_json(root/'gpu_preflight.json',report)
        print('PREFLIGHT',mode,json.dumps(result),flush=True)
        del model,optimizer,scaler,criterion,batch,outputs,loss,before,extra,loader,data,initial
        gc.collect();torch.cuda.empty_cache()
    report['valid']=True;report['completed_at']=now();publish_preflight(root,report)


def consolidate(root):
    from parcel_cascade.synthetic import synthetic_candidates,verify_completed
    settings=read(root/'config.json');candidates=synthetic_candidates(settings);results=[]
    for candidate in candidates:
        run=root/'trials'/candidate['name']
        if (run/'completion.json').exists():
            result=read(run/'summary.json');verify_completed(run,result);results.append(result)
    ranked=sorted(results,key=lambda r:(-r['full_ap50_hrnet'],-r['validation']['refined']['iou'],r['name']))
    save_json(root/'summary.json',dict(partial=len(results)!=len(candidates),results=ranked,test_evaluated=False,updated_at=now()))
    lines=['# CascadePSP: diversidade de coarses sintéticas','',f'Concluídos {len(results)}/{len(candidates)}. Mesmo número de updates; validação completa, sem teste.','',
           '| Candidato | Época | AP50 score HRNet (%) | AP50 próprio (%) | IoU (%) | Boundary IoU (%) | Updates / pulados |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in ranked:
        m=row['validation']['refined'];lines.append(f'| {row["name"]} | {row["best_epoch"]} | {100*row["full_ap50_hrnet"]:.3f} | {100*m["ap"]:.3f} | {100*m["iou"]:.3f} | {100*m["boundary_iou"]:.3f} | {row["optimizer_updates"]} / {row["skipped_optimizer_steps"]} |')
    (root/'README.md').write_text('\n'.join(lines)+'\n')


def run(root):
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify(root,inputs=False);c=read(root/'config.json')
        state=dict(status='waiting_for_segrefiner',pid=os.getpid(),after_campaign=c['after_campaign'],started_at=now(),test_evaluated=False)
        try:
            while not dependency_ready(c['after_campaign'],c['dependency_source_sha256'],c['dependency_queue_sha256']):
                state['updated_at']=now();save_json(root/'controller_status.json',state);time.sleep(15)
            state.update(status='running',gpu_released_at=now());save_json(root/'controller_status.json',state)
            verify(root)
            from scripts.run_temporal_median_experiment import run_stages
            run_stages(root,read(root/'queue.json'));consolidate(root)
            state.update(status='completed',completed_at=now())
        except BaseException as error:
            state.update(status='failed',error=repr(error),failed_at=now());raise
        finally:save_json(root/'controller_status.json',state)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','run','verify','preflight','trial'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--config',type=Path);parser.add_argument('--candidate')
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if not args.config:parser.error('--config required')
        prepare(root,read(args.config));return
    frozen=root/'code/scripts/run_cascade_synthetic_counts.py'
    if Path(__file__).resolve()!=frozen.resolve():
        command=[sys.executable,str(frozen),args.mode,'--root',str(root)]
        if args.candidate:command+=['--candidate',args.candidate]
        os.execv(sys.executable,command)
    if args.mode=='run':run(root);return
    verify(root)
    if args.mode=='verify':
        from parcel_cascade.synthetic import synthetic_candidates,verify_completed
        for candidate in synthetic_candidates(read(root/'config.json')):
            path=root/'trials'/candidate['name']
            if (path/'completion.json').exists():verify_completed(path,read(path/'summary.json'))
        return
    require_dependency(root)
    from scripts.run_hrnet import exclusive_lock
    with exclusive_lock(root/'gpu_execution.lock'):
        if args.mode=='preflight':preflight(root);return
        validate_preflight(root)
        from parcel_cascade.synthetic import synthetic_candidates
        from parcel_cascade.engine import train_candidate
        choices=[c for c in synthetic_candidates(read(root/'config.json')) if c['name']==args.candidate]
        if len(choices)!=1:parser.error('Unknown prepared candidate')
        train_candidate(root,choices[0]);consolidate(root)


if __name__=='__main__':main()
