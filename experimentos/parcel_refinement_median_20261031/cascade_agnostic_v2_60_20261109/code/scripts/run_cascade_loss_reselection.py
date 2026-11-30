#!/usr/bin/env python3
"""Replay only missing checkpoints in the original fixed-budget loss screen."""
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.cascade_loss_reselection import (recovery_plan,rank_losses,validate_result,selected_state,
                                             native_staging_root,verified_published_result,ap_ar_score,effective_plan)
from scripts.checkpoint_selection import verify_replay
from scripts.checkpoint_staging import Stager
SOURCE=Path('/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascadepsp_losses_20261101')


def now():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text())
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def verify(root):
    proof=read(root/'source_provenance.json')
    for name,expected in proof['files'].items():
        if digest(root/name)!=expected:raise ValueError('Frozen loss comparison changed: '+name)
    for name,expected in proof['external_files'].items():
        if digest(name)!=expected:raise ValueError('Original result changed: '+name)
    if digest(read(SOURCE/'config.json')['initial_checkpoint'])!=proof['initial_checkpoint_sha256']:
        raise ValueError('Pretrained checkpoint changed')


def prepare(root,fresh=False):
    if (root/'source_provenance.json').exists():
        if read(root/'plan.json').get('fresh_training',False)!=fresh:raise ValueError('Prepared campaign mode differs')
        verify(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('New comparison root must be empty')
    settings=read(SOURCE/'config.json');splits=read(SOURCE/'split_manifest.json')
    if settings['pilot_epochs']!=3 or len(splits['val_subset'])!=64 or len(splits['val_full'])!=482:
        raise ValueError('Expected original three-epoch screen')
    if any(r['fold'] not in (1,2,3) for r in splits['train']) or any(r['fold']!=4 for key in ('val_subset','val_full') for r in splits[key]):
        raise ValueError('Wrong train/validation folds')
    rows=[];external={}
    for mode in settings['inputs']:
        for loss in settings['losses']:
            name=mode+'_'+loss;run=SOURCE/'trials'/name;summary=read(run/'summary.json');history=read(run/'history.json')
            if summary['name']!=name or summary['input']!=mode or summary['loss']!=loss or summary['full_training'] or summary['test_evaluated'] or summary['completed_epoch']!=3:
                raise ValueError('Unexpected original pilot result')
            plan=(dict(fresh_training=True,max_epochs=3,replay_required=True,use_current_model=False)
                  if fresh else recovery_plan(history,summary))
            rows.append(dict(name=name,input=mode,loss=loss,**plan))
            for path in (run/'summary.json',run/'history.json',run/'validation_full/metrics.json'):
                external[str(path)]=digest(path)
    for path in (SOURCE/'source_provenance.json',SOURCE/'config.json',SOURCE/'split_manifest.json',SOURCE/'input_provenance.json'):
        external[str(path)]=digest(path)
    root.mkdir(parents=True,exist_ok=True)
    save(root/'plan.json',dict(candidates=rows,criterion='0.5*(AP50 all + AR50 all)',min_delta=1e-4,
         selection_patches=64,confirmation_patches=482,original_budget_epochs=3,fresh_training=fresh,test_evaluated=False,
         scope='Fresh online AP/AR screen' if fresh else 'Reselect epochs within original trajectories'))
    save(root/'config.json',settings)
    for item in rows:
        case=root/'cases'/item['name'];case.mkdir(parents=True)
        limited={**settings,'pilot_epochs':3 if fresh else item['epoch']}
        save(case/'config.json',limited);shutil.copy2(SOURCE/'split_manifest.json',case/'split_manifest.json')
    for name in ('run_cascade_loss_reselection.py','cascade_loss_reselection.py','checkpoint_selection.py','checkpoint_staging.py'):
        target=root/'code/scripts'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/'scripts'/name,target)
    # Reuse requires no GPU and appears first; all model recovery stays sequential.
    ordered=sorted(rows,key=lambda r:(r['replay_required'],r['name']))
    script=root/'code/scripts/run_cascade_loss_reselection.py'
    queue=[dict(name='candidate_'+r['name'],command=[sys.executable,'-u',str(script),'candidate','--root',str(root),'--candidate',r['name']]) for r in ordered]
    save(root/'queue.json',queue)
    files={str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file()}
    save(root/'source_provenance.json',dict(files=files,external_files=external,created_at=now(),
        initial_checkpoint_sha256=digest(settings['initial_checkpoint'])))
    print('Prepared:',len(rows),'candidates;',sum(r.get('max_epochs',r.get('epoch',0)) for r in rows if r['replay_required']),'training epochs; fresh=',fresh,flush=True)


def verify_original_inputs():
    for name,expected in read(SOURCE/'source_provenance.json')['files'].items():
        if digest(SOURCE/name)!=expected:raise ValueError('Original frozen source changed: '+name)
    settings=read(SOURCE/'config.json')
    for name,expected in read(SOURCE/'input_provenance.json')['files'].items():
        if digest(Path(settings['coarse_run'])/name)!=expected:raise ValueError('Original train/val input changed: '+name)


def audit_result(root,plan,result):
    history=read(result['history_path'])
    validate_result(result,effective_plan(plan,history))
    for name,expected in result['files_sha256'].items():
        if digest(name)!=expected:raise ValueError('Selected result file changed: '+name)
    if read(result['metrics_path'])!=result['validation']:raise ValueError('Selected confirmation metrics disagree')
    parent=Path(result['metrics_path']).parent
    expected={r['patch_id'] for r in read(SOURCE/'split_manifest.json')['val_full']}
    for folder in ('masks','probabilities'):
        if {int(p.stem) for p in (parent/folder).glob('*.npy')}!=expected:raise ValueError('Incomplete selected output coverage')
    if plan.get('fresh_training'):
        verify_replay(read(SOURCE/'trials'/plan['name']/'history.json'),history[:1],0)
    elif result['replayed']:
        verify_replay(read(SOURCE/'trials'/plan['name']/'history.json'),history,plan['epoch'])
    return dict(valid=True,epoch=result['epoch'],confirmation_patches=482,files_sha256=result['files_sha256'],test_evaluated=False)


def worker(root,plan):
    name=plan['name'];case=root/'cases'/name
    with (case/'candidate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify_original_inputs()
        native=native_staging_root(root,name)
        output=root/'results'/f'{name}.json';audit_path=case/'audit.json'
        published=read(audit_path) if audit_path.exists() else None
        if published is not None:verified_published_result(output,published)
        stager=Stager(case,native);stager.recover()
        for entry in stager.state['entries']:
            if entry['phase']=='archiving':stager.archive(entry)
        if output.exists():
            result=verified_published_result(output,published) if published is not None else read(output)
            audit_result(root,plan,result)
            for entry in stager.state['entries']:
                if entry['phase']=='staged':stager.archive(entry)
            audit=audit_result(root,plan,result)
            if published is not None:verified_published_result(output,published)
            else:
                audit['result_sha256']=digest(output);save(audit_path,audit)
            return
        original=SOURCE/'trials'/name
        if not plan['replay_required']:
            summary=read(original/'summary.json');model_path=original/'best_model.pth';history_path=original/'history.json'
            if digest(model_path)!=summary['checkpoint_sha256']:raise ValueError('Original selected checkpoint changed')
            validation=summary['validation'];metrics_path=original/'validation_full/metrics.json'
        else:
            stager.stage('trials',name,'candidate_'+name)
            sys.path.insert(0,str(SOURCE/'code'))
            from parcel_cascade.engine import train_candidate,evaluate
            if not Path(sys.modules[train_candidate.__module__].__file__).resolve().is_relative_to(SOURCE/'code'):
                raise ValueError('Replay must use the original frozen Cascade trainer')
            candidate={key:plan[key] for key in ('name','input','loss')}
            if plan.get('fresh_training'):
                # Only checkpoint selection changes. The original fixed-budget
                # trainer uses MultiStepLR, independent of validation scores.
                sys.modules[train_candidate.__module__].score=ap_ar_score
            summary=train_candidate(case,candidate,full=False)
            run=case/'trials'/name;history_path=run/'history.json'
            history=read(history_path);effective=effective_plan(plan,history)
            if plan.get('fresh_training'):
                verify_replay(read(original/'history.json'),history[:1],0)
                if summary['completed_epoch']!=3 or summary['best_epoch']!=effective['epoch']:raise ValueError('Fresh online selection mismatch')
            else:
                verify_replay(read(original/'history.json'),history,plan['epoch'])
                if summary['completed_epoch']!=plan['epoch']:raise ValueError('Replay ended at wrong epoch')
            if summary['best_epoch']==effective['epoch']:
                model_path=run/'best_model.pth';validation=summary['validation'];metrics_path=run/'validation_full/metrics.json'
                if digest(model_path)!=summary['checkpoint_sha256']:raise ValueError('Replay best checkpoint changed')
            else:
                import torch
                from torch.utils.tensorboard import SummaryWriter
                from parcel_cascade.model import build_model
                from parcel_cascade.data import CascadeDataset
                from parcel_cascade.losses import CascadeLoss
                from parcel_hrnet.engine import save_checkpoint
                payload=torch.load(run/'last_checkpoint.pt',map_location='cpu',weights_only=False)
                state=selected_state(payload,plan['epoch']);del payload
                model_path=run/'selected_ap_ar_model.pth';save_checkpoint(model_path,state)
                settings=read(case/'config.json');c=settings['training']
                model=build_model(settings['initial_checkpoint'],plan['input'],c['device']);model.load_state_dict(state,strict=True);del state
                dataset=CascadeDataset(settings['coarse_run'],read(case/'split_manifest.json')['val_full'],plan['input'])
                criterion=CascadeLoss(plan['loss']).to(c['device'])
                with SummaryWriter(str(case/'tensorboard/selected_ap_ar')) as writer:
                    validation=evaluate(model,dataset,criterion,c,writer,plan['epoch'],run/'validation_full_ap_ar')
                del model,criterion,dataset
                metrics_path=run/'validation_full_ap_ar/metrics.json'
        files={str(p):digest(p) for p in (model_path,metrics_path,history_path)}
        effective=effective_plan(plan,read(history_path))
        result=dict(**{key:effective[key] for key in ('name','input','loss','epoch')},validation=validation,
             replayed=plan['replay_required'] and not plan.get('fresh_training'),fresh_training=plan.get('fresh_training',False),checkpoint_path=str(model_path),metrics_path=str(metrics_path),
             history_path=str(history_path),files_sha256=files,test_evaluated=False)
        audit_result(root,plan,result);save(output,result)
        # The original trainer and additional evaluation have closed all writers.
        for entry in stager.state['entries']:
            if entry['phase']=='staged':stager.archive(entry)
        audit=audit_result(root,plan,result);audit['result_sha256']=digest(output);save(case/'audit.json',audit)
        print('SELECTED',name,'epoch',result['epoch'],'AP',validation['refined']['ap'],'AR',validation['refined']['ar'],flush=True)


def consolidate(root,require_complete=False):
    plans=read(root/'plan.json')['candidates'];rows=[]
    for plan in plans:
        path=root/'results'/f'{plan["name"]}.json';audit_path=root/'cases'/plan['name']/'audit.json'
        if not path.exists() or not audit_path.exists():continue
        audit=read(audit_path);result=verified_published_result(path,audit)
        audit_result(root,plan,result);rows.append(result)
    complete=len(rows)==len(plans)
    if require_complete and not complete:raise ValueError('All candidates must finish')
    winners=rank_losses(rows,{p['name'] for p in plans}) if complete else []
    coarse=rows[0]['validation']['coarse'] if rows else None
    if any(r['validation']['coarse']!=coarse for r in rows):raise ValueError('Loss candidates used different validation cohorts')
    report=dict(completed=len(rows),expected=len(plans),partial=not complete,fresh_training=read(root/'plan.json').get('fresh_training',False),results=rows,
        winners=[{key:w[key] for key in ('name','input','loss','epoch')} for w in winners],test_evaluated=False,updated_at=now())
    save(root/'summary.json',report)
    lines=['# CascadePSP — losses selecionadas por AP/AR','',f'Candidatos confirmados: {len(rows)}/{len(plans)}. Épocas escolhidas em 64 patches, losses comparadas em 482, mesmo orçamento original de três épocas. Sem teste ou treinamento completo novo.','',
           '| Entrada | Loss | Época | AP50 (%) | AR50 (%) | Média AP/AR (%) | IoU (%) | Boundary IoU (%) |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in sorted(rows,key=lambda r:(r['input'],-.5*(r['validation']['refined']['ap']+r['validation']['refined']['ar']),r['name'])):
        m=r['validation']['refined'];values=[m['ap'],m['ar'],.5*(m['ap']+m['ar']),m['iou'],m['boundary_iou']]
        lines.append(f'| {r["input"]} | {r["loss"]} | {r["epoch"]} | '+' | '.join(f'{100*v:.3f}' for v in values)+' |')
    if coarse:lines+=['',f'HRNet coarse: AP50 {100*coarse["ap"]:.3f}%, AR50 {100*coarse["ar"]:.3f}%.']
    if complete:lines+=['','Vencedores por entrada: '+', '.join(w['name'] for w in winners)+'.']
    (root/'README.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','candidate','report','verify']);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--candidate');parser.add_argument('--fresh',action='store_true')
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':prepare(root,args.fresh);return
    frozen=root/'code/scripts/run_cascade_loss_reselection.py'
    if Path(__file__).resolve()!=frozen.resolve():
        command=[sys.executable,str(frozen),args.mode,'--root',str(root)]
        if args.candidate:command+=['--candidate',args.candidate]
        os.execv(sys.executable,command)
    verify(root)
    if args.mode=='run':
        sys.path.insert(0,str(SOURCE/'code'))
        from scripts.run_temporal_median_experiment import run_stages
        run_stages(root,read(root/'queue.json'));consolidate(root,True)
    elif args.mode=='candidate':
        plans=[p for p in read(root/'plan.json')['candidates'] if p['name']==args.candidate]
        if len(plans)!=1:raise ValueError('Unknown frozen candidate')
        worker(root,plans[0]);consolidate(root)
    elif args.mode=='report':consolidate(root)


if __name__=='__main__':main()
