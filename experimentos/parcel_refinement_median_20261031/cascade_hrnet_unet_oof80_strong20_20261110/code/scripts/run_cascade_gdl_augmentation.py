#!/usr/bin/env python3
"""Queued 2x2 GDL/photometry ablation after the current AP/AR loss screen."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.cascade_gdl_ablation import ablation_candidates,dependency_ready,verify_manifest_files,final_summary_bytes
from scripts.cascade_loss_reselection import ap_ar_score,rank_losses,native_staging_root,verified_published_result
from scripts.checkpoint_selection import choose_epoch
from scripts.checkpoint_staging import Stager
from scripts.run_checkpoint_selection_comparison import read,save,digest,now

BASE=Path('/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031')


def verify_bootstrap(root):
    for name,value in read(root/'bootstrap_provenance.json')['files'].items():
        if digest(root/name)!=value:raise ValueError('Frozen ablation code/request changed: '+name)
    request=read(root/'request.json');source=Path(request['source_campaign'])
    if digest(source/'source_provenance.json')!=request['source_provenance_sha256']:raise ValueError('Dependency provenance changed')


def verify_resolved(root,arrays=False):
    proof=read(root/'resolved_provenance.json')
    for name,value in proof['files'].items():
        if digest(root/name)!=value:raise ValueError('Resolved ablation changed: '+name)
    for name,value in proof['external_files'].items():
        if digest(name)!=value:raise ValueError('Baseline selection changed: '+name)
    c=read(root/'config.json')
    if digest(c['initial_checkpoint'])!=proof['initial_checkpoint_sha256']:raise ValueError('Initial weights changed')
    if arrays:
        for name,value in read(root/'input_provenance.json')['files'].items():
            if digest(Path(c['coarse_run'])/name)!=value:raise ValueError('Train/validation input changed: '+name)


def prepare(root,settings):
    if (root/'bootstrap_provenance.json').exists():
        if read(root/'request.json')['settings']!=settings:raise ValueError('Existing ablation settings differ')
        verify_bootstrap(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('Ablation root must be empty')
    if settings['epochs']!=3 or set(settings['photometric'])!={'probability','brightness','contrast'}:raise ValueError('Invalid ablation settings')
    source=Path(settings['source_campaign']);root.mkdir(parents=True,exist_ok=True)
    request=dict(settings=settings,source_campaign=str(source),source_provenance_sha256=digest(source/'source_provenance.json'),
                 created_at=now(),test_evaluated=False)
    save(root/'request.json',request)
    for folder in ('parcel_cascade','parcel_segrefiner','parcel_hrnet','scripts','tests','configs'):
        shutil.copytree(ROOT/folder,root/'code'/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    names=[f'{mode}_{family}_{treatment}' for mode in ('rgb','10bands') for family in ('baseline','gdl') for treatment in ('geometry','photo')]
    script=root/'code/scripts/run_cascade_gdl_augmentation.py'
    def command(mode,*extra):return [sys.executable,'-u',str(script),mode,'--root',str(root),*extra]
    queue=[dict(name='resolve_baseline_after_current_screen',command=command('resolve')),
           dict(name='gpu_preflight',command=command('preflight'))]
    queue += [dict(name='candidate_'+name,command=command('candidate','--candidate',name)) for name in names]
    save(root/'queue.json',queue)
    files={str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file()}
    save(root/'bootstrap_provenance.json',dict(files=files,created_at=now()))
    print('Frozen GDL/augmentation ablation: waiting for',source,flush=True)


def resolve(root):
    if (root/'resolved_provenance.json').exists():verify_resolved(root);return
    request=read(root/'request.json');source=Path(request['source_campaign']);previous=None
    while True:
        verify_bootstrap(root)
        state=read(source/'pipeline_status.json');queue=read(source/'queue.json')
        summary_bytes=final_summary_bytes(source,state)
        summary=json.loads(summary_bytes) if summary_bytes is not None else None
        if dependency_ready(state,queue,summary):break
        count=sum(j['status']=='completed' for j in state['jobs'])
        save(root/'dependency_status.json',dict(status='waiting',completed=count,total=len(state['jobs']),updated_at=now()))
        if count!=previous:print('Waiting for current screen:',count,'/',len(state['jobs']),flush=True);previous=count
        time.sleep(10)
    if not summary.get('fresh_training'):raise ValueError('Expected fresh AP/AR source screen')
    verify_manifest_files(source,read(source/'source_provenance.json'))
    source_plans=read(source/'plan.json')['candidates']
    winners=rank_losses(summary['results'],{p['name'] for p in source_plans})
    expected=[{k:r[k] for k in ('name','input','loss','epoch')} for r in winners]
    if summary['winners']!=expected:raise ValueError('Baseline winners disagree with validation ranking')
    # Bind the bytes actually used, rather than re-reading a mutable summary.
    external={str(source/'summary.json'):hashlib.sha256(summary_bytes).hexdigest()}
    for row in summary['results']:
        path=source/'results'/f'{row["name"]}.json';audit_path=source/'cases'/row['name']/'audit.json'
        verified=verified_published_result(path,read(audit_path))
        if verified!=row:raise ValueError('Baseline summary differs from audited source result')
        for name,value in row['files_sha256'].items():
            if digest(name)!=value:raise ValueError('Baseline artifact changed')
        external[str(path)]=digest(path);external[str(audit_path)]=digest(audit_path)
    settings=read(source/'config.json');settings={**settings,'pilot_epochs':3,'checkpoint_selection':'mean_ap50_ar50'}
    candidates=ablation_candidates(winners)
    split=read(source/'cases'/winners[0]['name']/'split_manifest.json')
    splits={k:split[k] for k in ('train','val_subset','val_full')}
    if len(splits['val_subset'])!=64 or len(splits['val_full'])!=482 or any(r['fold'] not in (1,2,3) for r in splits['train']) or any(r['fold']!=4 for k in ('val_subset','val_full') for r in splits[k]):
        raise ValueError('Invalid geographic ablation split')
    for winner in winners:
        other=read(source/'cases'/winner['name']/'split_manifest.json')
        if any(other[k]!=splits[k] for k in splits):raise ValueError('Baseline inputs used different cohorts')
    save(root/'config.json',settings);save(root/'split_manifest.json',splits)
    save(root/'candidates.json',candidates);save(root/'baseline_selection.json',dict(winners=expected,criterion='mean_ap50_ar50',test_evaluated=False))
    # Original source screen provides train/validation-only cache hashes.
    original=BASE/'cascadepsp_losses_20261101/input_provenance.json'
    source_proof=read(source/'source_provenance.json')
    if source_proof['external_files'].get(str(original))!=digest(original):raise ValueError('Source input manifest changed')
    save(root/'input_provenance.json',read(original));external[str(original)]=digest(original)
    for candidate in candidates:
        case=root/'cases'/candidate['name'];case.mkdir(parents=True,exist_ok=True)
        training={**settings['training'],'photometric':request['settings']['photometric'] if candidate['photometric'] else None}
        save(case/'config.json',{**settings,'training':training})
        save(case/'split_manifest.json',splits)
    files={str(p.relative_to(root)):digest(p) for name in ('cases','config.json','split_manifest.json','candidates.json','baseline_selection.json','input_provenance.json')
           for p in ((root/name).rglob('*') if (root/name).is_dir() else [root/name]) if p.is_file()}
    save(root/'resolved_provenance.json',dict(files=files,external_files=external,initial_checkpoint_sha256=source_proof['initial_checkpoint_sha256'],created_at=now()))
    verify_resolved(root,arrays=True)
    save(root/'dependency_status.json',dict(status='completed',source_summary_sha256=digest(source/'summary.json'),updated_at=now()))
    print('Resolved baseline losses:',expected,flush=True)


def preflight(root):
    verify_resolved(root,arrays=True)
    if (root/'preflight.json').exists():
        proof=read(root/'preflight.json')
        if not proof['valid'] or proof['resolved_sha256']!=digest(root/'resolved_provenance.json'):raise ValueError('Preflight no longer matches')
        return
    import torch
    from torch.utils.data import DataLoader
    from torch.utils.tensorboard import SummaryWriter
    from parcel_cascade.data import CascadeDataset
    from parcel_cascade.model import build_model
    from parcel_cascade.losses import CascadeLoss
    from parcel_cascade.engine import seed,evaluate
    results=[];config=read(root/'config.json');c=config['training'];splits=read(root/'split_manifest.json')
    torch.set_num_threads(c['cpu_threads']);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    for mode in ('rgb','10bands'):
        seed(c['seed']);model=build_model(config['initial_checkpoint'],mode,c['device']);model.train()
        photo=read(root/'request.json')['settings']['photometric']
        data=CascadeDataset(config['coarse_run'],splits['train'][:c['batch_size']],mode,True,photo,c['seed']);data.set_epoch(1)
        batch=next(iter(DataLoader(data,batch_size=c['batch_size'])));batch={k:v.to(c['device']) for k,v in batch.items() if isinstance(v,torch.Tensor)}
        optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
        scaler=torch.amp.GradScaler('cuda',enabled=c['amp'],init_scale=1024.);criterion=CascadeLoss('gdl').to(c['device'])
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast('cuda',enabled=c['amp']):outputs=model(batch['image'],batch['coarse_mask'])
        loss,components=criterion(outputs,batch['target'],batch['valid_mask'])
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite GDL GPU loss')
        scaler.scale(loss).backward();scaler.unscale_(optimizer)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),c['grad_clip'])
        if not torch.isfinite(norm):raise FloatingPointError('Nonfinite GDL GPU gradient')
        extra=None
        if mode=='10bands':
            extra=float(model.feats.conv1.weight.grad[:,3:10].abs().sum())
            if extra<=0:raise ValueError('Extra bands did not receive gradients')
        scaler.step(optimizer);scaler.update()
        val=CascadeDataset(config['coarse_run'],splits['val_subset'][:1],mode)
        with SummaryWriter(str(root/'tensorboard/preflight'/mode)) as writer:
            for k,v in components.items():writer.add_scalar('optimization/'+k,v,1)
            metrics=evaluate(model,val,criterion,c,writer,1,root/'preflight_outputs'/mode)
        results.append(dict(input=mode,loss=components,gradient_norm=float(norm),extra_band_gradient=extra,peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,validation=metrics))
        del model,optimizer,scaler,criterion,outputs,loss,batch;torch.cuda.empty_cache()
    save(root/'preflight.json',dict(valid=True,resolved_sha256=digest(root/'resolved_provenance.json'),results=results,test_evaluated=False))


def audit_result(root,candidate,row):
    if any(row[k]!=candidate[k] for k in ('name','input','loss','photometric','family')) or row['test_evaluated']:
        raise ValueError('Result candidate mismatch')
    for name,value in row['files_sha256'].items():
        if digest(name)!=value:raise ValueError('Result artifact changed: '+name)
    history=read(row['history_path']);summary=read(row['summary_path'])
    if [r['epoch'] for r in history]!=[0,1,2,3] or choose_epoch(history)['epoch']!=row['epoch']:
        raise ValueError('Selected epoch/budget mismatch')
    if summary['best_epoch']!=row['epoch'] or summary['completed_epoch']!=3 or summary['validation']!=row['validation'] or summary['checkpoint_sha256']!=row['files_sha256'][row['checkpoint_path']]:
        raise ValueError('Checkpoint/confirmation association mismatch')
    if row['validation']['patches']!=482 or read(row['metrics_path'])!=row['validation']:raise ValueError('Confirmation mismatch')
    expected={r['patch_id'] for r in read(root/'split_manifest.json')['val_full']}
    for folder in ('masks','probabilities'):
        if {int(p.stem) for p in (Path(row['metrics_path']).parent/folder).glob('*.npy')}!=expected:raise ValueError('Incomplete exports')


def candidate_worker(root,candidate):
    verify_resolved(root,arrays=True)
    proof=read(root/'preflight.json')
    if not proof['valid'] or proof['resolved_sha256']!=digest(root/'resolved_provenance.json'):raise ValueError('GPU preflight required')
    name=candidate['name'];case=root/'cases'/name;output=root/'results'/f'{name}.json';audit_path=case/'audit.json'
    with (case/'candidate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        published=read(audit_path) if audit_path.exists() else None
        if published is not None:verified_published_result(output,published)
        stager=Stager(case,native_staging_root(root,name));stager.recover()
        for entry in stager.state['entries']:
            if entry['phase']=='archiving':stager.archive(entry)
        if output.exists():row=verified_published_result(output,published) if published is not None else read(output)
        else:
            stager.stage('trials',name,'candidate_'+name)
            from parcel_cascade import engine
            engine.score=ap_ar_score
            summary=engine.train_candidate(case,{k:candidate[k] for k in ('name','input','loss')},full=False)
            run=case/'trials'/name;paths=dict(checkpoint_path=str(run/'best_model.pth'),metrics_path=str(run/'validation_full/metrics.json'),history_path=str(run/'history.json'),summary_path=str(run/'summary.json'))
            row=dict(**candidate,**paths,epoch=summary['best_epoch'],validation=summary['validation'],files_sha256={p:digest(p) for p in paths.values()},test_evaluated=False)
            audit_result(root,candidate,row);save(output,row)
        audit_result(root,candidate,row)
        for entry in stager.state['entries']:
            if entry['phase']=='staged':stager.archive(entry)
        audit_result(root,candidate,row)
        if published is not None:verified_published_result(output,published)
        else:save(audit_path,dict(valid=True,result_sha256=digest(output),files_sha256=row['files_sha256'],test_evaluated=False))


def consolidate(root):
    verify_resolved(root)
    candidates=read(root/'candidates.json');rows=[]
    for item in candidates:
        path=root/'results'/f'{item["name"]}.json';audit_path=root/'cases'/item['name']/'audit.json'
        if not path.exists() or not audit_path.exists():continue
        row=verified_published_result(path,read(audit_path));audit_result(root,item,row);rows.append(row)
    winners=rank_losses(rows,{c['name'] for c in candidates}) if len(rows)==8 else []
    save(root/'summary.json',dict(completed=len(rows),expected=8,partial=len(rows)<8,results=rows,winners=[{k:w[k] for k in ('name','input','loss','photometric','epoch')} for w in winners],test_evaluated=False))
    lines=['# CascadePSP — GDL e brightness/contrast','',f'Candidatos confirmados: {len(rows)}/8. Três épocas por candidato; seleção AP/AR em 64 patches, confirmação em 482; sem teste.','',
           '| Entrada | Loss | Brilho/contraste | Época | AP50 (%) | AR50 (%) | Média AP/AR (%) | IoU (%) | Boundary IoU (%) |','| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in sorted(rows,key=lambda r:(r['input'],-ap_ar_score(r['validation']))):
        m=r['validation']['refined'];lines.append(f'| {r["input"]} | {r["loss"]} | {r["photometric"]} | {r["epoch"]} | '+' | '.join(f'{100*v:.3f}' for v in (m['ap'],m['ar'],.5*(m['ap']+m['ar']),m['iou'],m['boundary_iou']))+' |')
    if winners:lines+=['','Vencedores por entrada: '+', '.join(w['name'] for w in winners)+'.']
    (root/'README.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','resolve','preflight','candidate','report','verify']);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--config',type=Path);parser.add_argument('--candidate')
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if not args.config:parser.error('--config required')
        prepare(root,read(args.config));return
    frozen=root/'code/scripts/run_cascade_gdl_augmentation.py'
    if Path(__file__).resolve()!=frozen.resolve():
        command=[sys.executable,str(frozen),args.mode,'--root',str(root)]
        if args.candidate:command+=['--candidate',args.candidate]
        os.execv(sys.executable,command)
    verify_bootstrap(root)
    if args.mode=='run':
        from scripts.run_temporal_median_experiment import run_stages
        run_stages(root,read(root/'queue.json'));consolidate(root)
    elif args.mode=='resolve':resolve(root)
    elif args.mode=='preflight':preflight(root)
    elif args.mode=='candidate':
        rows=[c for c in read(root/'candidates.json') if c['name']==args.candidate]
        if len(rows)!=1:raise ValueError('Unknown ablation candidate')
        candidate_worker(root,rows[0]);consolidate(root)
    elif args.mode=='report':verify_resolved(root);consolidate(root)

if __name__=='__main__':main()
