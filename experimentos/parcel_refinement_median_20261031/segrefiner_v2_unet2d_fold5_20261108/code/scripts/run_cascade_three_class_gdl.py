#!/usr/bin/env python3
"""Freeze and run two full three-class GDL cascades, followed by selected tests."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.cascade_three_class_protocol import patch_provenance,digest
from scripts.checkpoint_staging import Stager
from scripts.cascade_loss_reselection import native_staging_root


def read(path):return json.loads(Path(path).read_text())
def now():return datetime.now(timezone.utc).isoformat()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def verify(root,arrays=False):
    proof=read(root/'source_provenance.json')
    for name,value in proof['files'].items():
        if digest(root/name)!=value:raise ValueError('Frozen three-class experiment changed: '+name)
    for name,value in proof['external_files'].items():
        if digest(name)!=value:raise ValueError('Reference provenance changed: '+name)
    config=read(root/'config.json')
    if digest(config['initial_checkpoint'])!=proof['initial_checkpoint_sha256']:raise ValueError('Initial checkpoint changed')
    if arrays:
        for name,value in read(root/'input_provenance.json')['files'].items():
            if digest(Path(config['coarse_run'])/name)!=value:raise ValueError('Three-class train/val input changed: '+name)


def prepare(root,config):
    if (root/'source_provenance.json').exists():
        if read(root/'config.json')!=config:raise ValueError('Prepared config differs')
        verify(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('New root must be empty')
    if config['inputs']!=['rgb','10bands'] or config['classes']!=['background','crop','margin'] or config['void_label']!=19:
        raise ValueError('Fixed three-class protocol required')
    c=config['training']
    if not 1<=c['epochs']<=30 or c['batch_size']!=4 or c['patience']!=6 or c['min_delta']!=1e-4:raise ValueError('Full training protocol mismatch')
    reference=Path(config['reference_campaign']);original=read(reference/'split_manifest.json')
    splits={k:original[k] for k in ('train','val_full','test')}
    expected={'train':1455,'val_full':482,'test':496};allowed={'train':(1,2,3),'val_full':(4,),'test':(5,)}
    ids=[]
    for name,rows in splits.items():
        if len(rows)!=expected[name] or any(r['fold'] not in allowed[name] for r in rows):raise ValueError('Fixed geographic split mismatch')
        ids.extend(r['patch_id'] for r in rows)
    if len(set(ids))!=2433:raise ValueError('Overlapping or duplicate patches')
    cache=Path(config['coarse_run']);manifest=cache/'inputs/manifest.json'
    if read(manifest).get('temporal_mode')!='median':raise ValueError('Temporal median cache required')
    previous=read(reference/'input_provenance.json')['files'];test_previous=read(reference/'test_input_provenance.json')['files']
    files={};test_files={}
    for split,rows in splits.items():
        for row in rows:
            result=patch_provenance(cache,row,test_previous if split=='test' else previous,verify_arrays=split!='test')
            (test_files if split=='test' else files).update(result)
    root.mkdir(parents=True,exist_ok=True)
    for folder in ('parcel_cascade','parcel_segrefiner','parcel_hrnet','scripts','tests','configs'):
        shutil.copytree(ROOT/folder,root/'code'/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT/'CASCADEPSP_THREE_CLASS_GDL.md',root/'PROTOCOL.md')
    save(root/'config.json',config);save(root/'split_manifest.json',splits)
    save(root/'input_provenance.json',dict(files=files,test_arrays_accessed=False))
    save(root/'test_input_provenance.json',dict(files=test_files,arrays_verified_only_after_training=True))
    script=root/'code/scripts/run_cascade_three_class_gdl.py'
    def command(mode,*extra):return [sys.executable,'-u',str(script),mode,'--root',str(root),*extra]
    queue=[dict(name='gpu_preflight',command=command('preflight'))]
    for mode in config['inputs']:
        queue += [dict(name='train_'+mode,command=command('train','--input',mode)),dict(name='test_'+mode,command=command('test','--input',mode))]
    queue += [dict(name='final_report',command=command('report'))]
    save(root/'queue.json',queue)
    proof={str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file()}
    external={str(p):digest(p) for p in (reference/'config.json',reference/'split_manifest.json',reference/'input_provenance.json',reference/'test_input_provenance.json',manifest)}
    save(root/'source_provenance.json',dict(files=proof,external_files=external,initial_checkpoint_sha256=digest(config['initial_checkpoint']),created_at=now()))
    save(root/'prepared.json',dict(counts=expected,classes=config['classes'],criterion='mean AP50/AR50 on full validation',test_arrays_accessed=False,created_at=now()))
    print('Prepared two full three-class GDL models:',expected,flush=True)


def preflight(root):
    verify(root,arrays=True)
    path=root/'preflight.json'
    if path.exists():
        proof=read(path)
        if not proof['valid'] or proof['source_provenance_sha256']!=digest(root/'source_provenance.json'):raise ValueError('Preflight changed')
        return
    from scripts.preflight_cascade_three_class import run_preflight
    result=run_preflight(read(root/'config.json'),read(root/'split_manifest.json'),root/'preflight_raw.json')
    result['source_provenance_sha256']=digest(root/'source_provenance.json');save(path,result)


def staged(root):
    stager=Stager(root,native_staging_root(root,'models'))
    stager.recover()
    for entry in stager.state['entries']:
        if entry['phase']=='archiving':stager.archive(entry)
    return stager


def execute(root,mode,is_test):
    proof=read(root/'preflight.json')
    if not proof['valid'] or proof['source_provenance_sha256']!=digest(root/'source_provenance.json'):raise ValueError('Real GPU preflight required')
    with (root/(mode+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stager=staged(root)
        from parcel_cascade.three_class_training import train,test
        if not is_test:
            stager.stage('full',mode,'test_'+mode)
            return train(root,mode)
        result=test(root,mode)
        for entry in stager.state['entries']:
            if entry['kind']=='full' and entry['name']==mode and entry['phase']=='staged':stager.archive(entry)
        # Recheck metadata and all native outputs after archival publication.
        return test(root,mode)


def report(root):
    from parcel_cascade.three_class_training import selected_training_summary,audit_outputs
    config=read(root/'config.json');splits=read(root/'split_manifest.json');rows=[]
    for mode in config['inputs']:
        selected=selected_training_summary(root,mode)
        run=root/'full'/mode;test_report=read(run/'test/report.json');audit=read(run/'test/provenance_audit.json')
        if not audit['valid'] or audit['report_sha256']!=digest(run/'test/report.json') or audit['metrics_sha256']!=digest(run/'test/metrics.json'):
            raise ValueError('Final test audit changed')
        if test_report['checkpoint_sha256']!=selected['checkpoint_sha256'] or test_report['best_epoch']!=selected['best_epoch']:
            raise ValueError('Test checkpoint selection mismatch')
        audit_outputs(run/'test',[r['patch_id'] for r in splits['test']])
        rows.append(dict(input=mode,training=selected,test=test_report))
    save(root/'summary.json',dict(results=rows,completed_inputs=[r['input'] for r in rows],classes=config['classes'],selection_source='validation_only',completed_at=now()))
    lines=['# CascadePSP três classes — GDL, treinamento completo','','Métricas binárias de teste; margem colapsada para background somente na avaliação; void excluído. Modelo e loss mantêm três classes.','',
           '| Modelo | Melhor época | IoU (%) | Recall (%) | Precision (%) | AP50 (%) | AR50 (%) | Boundary IoU (%) | GTC |','| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    coarse=rows[0]['test']['metrics']['coarse']
    lines.append('| HRNet OOF coarse | — | '+' | '.join(f'{100*coarse[k]:.3f}' for k in ('iou','recall','precision','ap','ar','boundary_iou'))+f' | {coarse["gtc"]:.5f} |')
    for row in rows:
        m=row['test']['metrics']['refined'];lines.append(f'| {row["input"]} | {row["training"]["best_epoch"]} | '+' | '.join(f'{100*m[k]:.3f}' for k in ('iou','recall','precision','ap','ar','boundary_iou'))+f' | {m["gtc"]:.5f} |')
    lines+=['','Softmax três classes, argmax==crop no binário; probabilidades completas/classes/máscaras e AP/AR small/medium nos JSONs e TensorBoard.']
    (root/'README.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','preflight','train','test','report','verify']);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--config',type=Path);parser.add_argument('--input',choices=['rgb','10bands'])
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if not args.config:parser.error('--config required')
        prepare(root,read(args.config));return
    frozen=root/'code/scripts/run_cascade_three_class_gdl.py'
    if Path(__file__).resolve()!=frozen.resolve():
        command=[sys.executable,str(frozen),args.mode,'--root',str(root)]
        if args.input:command+=['--input',args.input]
        os.execv(sys.executable,command)
    verify(root,arrays=args.mode in ('train','preflight'))
    if args.mode=='run':
        from scripts.run_temporal_median_experiment import run_stages
        run_stages(root,read(root/'queue.json'))
    elif args.mode=='preflight':preflight(root)
    elif args.mode in ('train','test'):
        if not args.input:parser.error('--input required')
        execute(root,args.input,args.mode=='test')
    elif args.mode=='report':report(root)


if __name__=='__main__':main()
