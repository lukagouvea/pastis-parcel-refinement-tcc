#!/usr/bin/env python3
"""Reselect four existing histories; replay only the missing RGB SegRefiner epoch."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.checkpoint_selection import (choose_epoch,validation_record,verify_replay,confirmed_validation,
                                         confirmation_hashes,verify_confirmation_hashes)

BASE=Path('/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031')


def now():return datetime.now(timezone.utc).isoformat()


def read(path):return json.loads(Path(path).read_text())


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def verify(root):
    proof=read(root/'source_provenance.json')
    for name,expected in proof['files'].items():
        if digest(root/name)!=expected:raise ValueError('Comparison source changed: '+name)
    for name,expected in proof['external_files'].items():
        if digest(name)!=expected:raise ValueError('Original campaign changed: '+name)


def prepare(root):
    if (root/'source_provenance.json').exists():verify(root);return
    if root.exists() and any(root.iterdir()):raise ValueError('Comparison root must be empty')
    specs=[('cascade_rgb','cascadepsp_losses_20261101','full/rgb_bce_edge'),
           ('cascade_10bands','cascadepsp_losses_20261101','full/10bands_bce_edge'),
           ('segrefiner_rgb','segrefiner_spectral_pilot_20261102','rgb'),
           ('segrefiner_10bands','segrefiner_spectral_pilot_20261102','ten_bands')]
    selections=[];external={}
    for name,campaign,relative in specs:
        source=BASE/campaign;run=source/relative;summary=read(run/'summary.json');history=read(run/'history.json')
        if summary['test_evaluated'] or summary['validation']['patches']!=482:raise ValueError('Validation-only comparison required')
        selected=choose_epoch(history);old_epoch=summary['best_epoch']
        replay_required=validation_record(selected)['patches']!=482 and selected['epoch']!=old_epoch
        if replay_required and name!='segrefiner_rgb':raise ValueError('Unexpected missing checkpoint')
        selections.append(dict(name=name,source=str(source),run=str(run),old_epoch=old_epoch,
            selected_epoch=selected['epoch'],selection_patches=validation_record(selected)['patches'],
            selection_score=.5*(validation_record(selected)['refined']['ap']+validation_record(selected)['refined']['ar']),
            replay_required=replay_required,selected_record=selected))
        for path in (source/'source_provenance.json',run/'history.json',run/'summary.json',run/'best_model.pth'):
            external[str(path)]=digest(path)
    root.mkdir(parents=True,exist_ok=True)
    settings=dict(created_at=now(),criterion='0.5*(validation AP50 all + validation AR50 all)',min_delta=1e-4,
                  chronological_tie_break=True,scope='Existing epoch trajectories; selection only; no new loss search',test_evaluated=False)
    save(root/'config.json',settings);save(root/'selection.json',dict(variants=selections,test_evaluated=False))
    for name in ('checkpoint_selection.py','run_checkpoint_selection_comparison.py'):
        target=root/'code/scripts'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/'scripts'/name,target)
    source=BASE/'segrefiner_spectral_pilot_20261102';replay=root/'replay_segrefiner_rgb'
    replay.mkdir();config=read(source/'pilot_config.json');config['epochs_per_candidate']=1
    save(replay/'pilot_config.json',config);shutil.copy2(source/'split_manifest.json',replay/'split_manifest.json')
    replay_files={name:digest(replay/name) for name in ('pilot_config.json','split_manifest.json')}
    save(replay/'source_provenance.json',dict(files=replay_files,upstream_source_sha256=digest(source/'source_provenance.json'),
        rationale='Exact frozen original code replay to epoch 1; original geometric controller/scheduler unchanged; no test'))
    external[str(source/'input_provenance.json')]=digest(source/'input_provenance.json')
    external[str(source/'pilot_config.json')]=digest(source/'pilot_config.json')
    external[str(source/'split_manifest.json')]=digest(source/'split_manifest.json')
    files={str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file()}
    save(root/'source_provenance.json',dict(files=files,external_files=external,created_at=now()))
    save(root/'status.json',dict(status='prepared',test_evaluated=False,created_at=now()))
    print('Prepared four comparisons; one epoch RGB SegRefiner replay required',flush=True)


def replay(root):
    sys.path.insert(0,str(BASE/'segrefiner_spectral_pilot_20261102/code'))
    from scripts.run_temporal_median_experiment import run_stages
    script=root/'code/scripts/run_checkpoint_selection_comparison.py'
    commands=[dict(name='segrefiner_rgb_epoch_1',command=[sys.executable,'-u',str(script),'replay-worker','--root',str(root)])]
    run_stages(root,commands)
    consolidate(root)


def replay_worker(root):
    source=BASE/'segrefiner_spectral_pilot_20261102';run=root/'replay_segrefiner_rgb'
    # Verify original immutable code/config and exact original train/val inputs.
    for name,expected in read(source/'source_provenance.json')['files'].items():
        if digest(source/name)!=expected:raise ValueError('Frozen replay code changed: '+name)
    inputs=read(source/'input_provenance.json')
    if digest(inputs['initial_checkpoint'])!=inputs['initial_checkpoint_sha256']:raise ValueError('Initial checkpoint changed')
    for relative,expected in inputs['files'].items():
        if digest(Path(inputs['coarse_run'])/relative)!=expected:raise ValueError('Replay input changed: '+relative)
    for name,expected in read(run/'source_provenance.json')['files'].items():
        if digest(run/name)!=expected:raise ValueError('Replay configuration changed')
    splits=read(run/'split_manifest.json')
    if any(r['fold'] not in (1,2,3) for r in splits['train']) or any(r['fold']!=4 for key in ('val_subset','val_full') for r in splits[key]):
        raise ValueError('Replay geographic split mismatch')
    sys.path.insert(0,str(source/'code'))
    from parcel_segrefiner.pilot import run_trial
    if not Path(sys.modules[run_trial.__module__].__file__).resolve().is_relative_to(source/'code'):
        raise ValueError('Replay must import original frozen trainer')
    result=run_trial(run,candidate_name='rgb')
    original=read(source/'rgb/history.json');reproduced=read(run/'rgb/history.json')
    verify_replay(original,reproduced,1)
    if result['best_epoch']!=1 or result['full_validation_patches']!=482 or result['test_evaluated']:
        raise ValueError('Unexpected replay confirmation')
    if result['validation']!=read(run/'rgb/validation_full/metrics.json'):
        raise ValueError('Replay summary and full validation metrics disagree')
    save(root/'replay_audit.json',dict(valid=True,epochs_compared=[0,1],absolute_tolerance=1e-6,
        source_history_sha256=digest(source/'rgb/history.json'),replay_history_sha256=digest(run/'rgb/history.json'),
        checkpoint_sha256=digest(run/'rgb/best_model.pth'),confirmation_sha256=confirmation_hashes(run/'rgb'),test_evaluated=False))


def consolidate(root):
    selections=read(root/'selection.json')['variants'];rows=[]
    replay_run=root/'replay_segrefiner_rgb/rgb'
    for item in selections:
        summary=read(Path(item['run'])/'summary.json');selected=item['selected_record']
        if item['replay_required']:
            if not read(root/'replay_audit.json')['valid']:raise ValueError('Unverified replay')
            audit=read(root/'replay_audit.json')
            verify_confirmation_hashes(replay_run,audit['confirmation_sha256'])
            if digest(replay_run/'history.json')!=audit['replay_history_sha256'] or digest(replay_run/'best_model.pth')!=audit['checkpoint_sha256']:
                raise ValueError('Replay confirmation changed after verification')
            new_summary=read(replay_run/'summary.json')
        else:new_summary=summary
        new=confirmed_validation(selected,new_summary);old=summary['validation'];coarse=old['coarse']
        if new['coarse']!=coarse:raise ValueError('Different coarse validation cohorts')
        row=dict(name=item['name'],old_epoch=item['old_epoch'],selected_epoch=item['selected_epoch'],
            selection_patches=item['selection_patches'],confirmation_patches=482,
            old=old['refined'],new=new['refined'],coarse=coarse,
            gains={k:new['refined'][k]-old['refined'][k] for k in ('iou','boundary_iou','ap','ar','recall','precision')})
        rows.append(row)
    report=dict(criterion=read(root/'config.json')['criterion'],results=rows,test_evaluated=False,completed_at=now(),
                caveat='Retrospective checkpoint selection within existing trajectories; Cascade full and SegRefiner three-epoch pilot')
    save(root/'summary.json',report)
    lines=['# Seleção por AP/AR — comparação de checkpoints','',
        'Resultados em 482 patches de validação por variante; nenhum teste usado. Seleção por média AP50/AR50, min_delta 1e-4 e desempate cronológico. CascadePSP: treino completo BCE+Edge; SegRefiner: piloto BCE de três épocas. Nenhuma mudança de loss, arquitetura ou trajetória de otimização.','',
        '| Variante | Época anterior → AP/AR | AP50 anterior → novo (%) | AR50 anterior → novo (%) | IoU anterior → novo (%) | Boundary IoU anterior → novo (%) |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        lines.append(f'| {row["name"]} | {row["old_epoch"]} → {row["selected_epoch"]} | '+
            ' | '.join(f'{100*row["old"][k]:.3f} → {100*row["new"][k]:.3f}' for k in ('ap','ar','iou','boundary_iou'))+' |')
    lines+=['','HRNet coarse: AP50 '+f'{100*rows[0]["coarse"]["ap"]:.3f}% e AR50 {100*rows[0]["coarse"]["ar"]:.3f}% na mesma validação.',
        '', 'CascadePSP seleciona na validação completa já registrada em cada época. SegRefiner seleciona nos mesmos 64 patches do piloto e confirma em 482. RGB época 1 foi recuperado com replay do código congelado original, verificado contra loss/métricas das épocas 0–1 com tolerância absoluta 1e-6.',
        '', 'Os modelos CascadePSP RGB e SegRefiner dez bandas já selecionavam as mesmas épocas; suas métricas permanecem idênticas. Checkpoint CascadePSP dez bandas época 9 não foi recuperado para inferência: a comparação usa suas métricas completas preservadas no histórico. Nenhum teste foi executado nesta comparação.']
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    with (root/'comparison.csv').open('w',newline='') as stream:
        flattened=[]
        for row in rows:
            for criterion in ('old','new','coarse'):
                m=row[criterion]
                flattened.append(dict(name=row['name'],criterion=criterion,**{k:m[k] for k in ('iou','boundary_iou','ap','ar','recall','precision','gtc')},
                    **{f'{size}_{key}':m['by_size'][size][key] for size in ('small','medium') for key in ('ap50','ar50')}))
        writer=csv.DictWriter(stream,fieldnames=list(flattened[0]));writer.writeheader();writer.writerows(flattened)
    save(root/'status.json',dict(status='completed',completed_at=now(),test_evaluated=False))
    print('\n'.join(lines),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','replay-worker','report','verify']);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':prepare(root);return
    frozen=root/'code/scripts/run_checkpoint_selection_comparison.py'
    if Path(__file__).resolve()!=frozen.resolve():os.execv(sys.executable,[sys.executable,str(frozen),args.mode,'--root',str(root)])
    verify(root)
    if args.mode=='run':replay(root)
    elif args.mode=='replay-worker':replay_worker(root)
    elif args.mode=='report':consolidate(root)


if __name__=='__main__':main()
