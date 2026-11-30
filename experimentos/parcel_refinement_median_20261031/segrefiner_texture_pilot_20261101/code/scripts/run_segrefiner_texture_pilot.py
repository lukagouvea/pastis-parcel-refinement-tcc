#!/usr/bin/env python3
"""Prepare and run paired, validation-only SegRefiner texture ablations."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys
import os

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from parcel_hrnet.engine import digest,save_json
from parcel_segrefiner.pilot import pilot_split,run_trial
from parcel_segrefiner.training import validate_config
from scripts.run_hrnet import exclusive_lock
from scripts.run_temporal_median_experiment import run_stages


def now():return datetime.now(timezone.utc).isoformat()


def verify(root):
    proof=json.loads((root/'source_provenance.json').read_text())
    for relative,expected in proof['files'].items():
        if digest(root/relative)!=expected:raise ValueError(f'Frozen pilot changed: {relative}')
    inputs=json.loads((root/'input_provenance.json').read_text())
    if digest(inputs['initial_checkpoint'])!=inputs['initial_checkpoint_sha256']:raise ValueError('Initial weights changed')
    for relative,expected in inputs['files'].items():
        if digest(Path(inputs['coarse_run'])/relative)!=expected:raise ValueError(f'Pilot input changed: {relative}')


def prepare(root,settings):
    source=Path(settings['source_training_run']).resolve()
    base=json.loads((source/'config.json').read_text());validate_config(base)
    if json.loads((source/'status.json').read_text())['status']!='completed':raise ValueError('Reference campaign must be complete')
    if base.get('temporal_mode')!='median' or base['initial_stage']!='decoder':raise ValueError('Pilot expects the median decoder baseline')
    weights=settings['texture_weights'];epochs=settings['epochs_per_candidate']
    if not weights or len(set(weights))!=len(weights) or any(w<0 for w in weights):raise ValueError('Distinct nonnegative texture weights required')
    if not 1<=epochs<=3 or epochs>=base['min_stage_epochs']:raise ValueError('This initial pilot is capped at three decoder epochs')
    config={**settings,'source_training_run':str(source),'base_config':base}
    if (root/'pilot_config.json').exists():
        if json.loads((root/'pilot_config.json').read_text())!=config:raise ValueError('Existing pilot config differs')
        verify(root);return
    source_manifest=json.loads((source/'split_manifest.json').read_text())
    splits=pilot_split(source_manifest,settings['validation_subset_size'],base['seed'])
    previous=json.loads((source/'input_provenance.json').read_text())
    files={}
    for row in splits['train']+splits['val_full']:
        pid=row['patch_id']
        for relative in (f'inputs/images/{pid}.npy',f'inputs/targets/{pid}.npy',
                         f'coarse/official_out_of_fold/masks/{pid}.npy',f'coarse/official_out_of_fold/probabilities/{pid}.npy',
                         f'coarse/official_out_of_fold/metadata/{pid}.json'):
            expected=previous['files'][relative]
            if digest(Path(base['coarse_run'])/relative)!=expected:raise ValueError(f'Pilot input changed: {relative}')
            files[relative]=expected
    initial=base['initial_checkpoint']
    if digest(initial)!=previous['initial_checkpoint_sha256']:raise ValueError('Reference initialization changed')
    root.mkdir(parents=True,exist_ok=True)
    for name in ('parcel_segrefiner','parcel_hrnet','scripts','tests','configs'):
        shutil.copytree(ROOT/name,root/'code'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    save_json(root/'pilot_config.json',config);save_json(root/'split_manifest.json',splits)
    save_json(root/'input_provenance.json',dict(coarse_run=base['coarse_run'],initial_checkpoint=initial,
              initial_checkpoint_sha256=previous['initial_checkpoint_sha256'],files=files,
              reference_source_sha256=digest(source/'source_provenance.json'),test_arrays_accessed=False))
    commands=[dict(name=f'texture_{weight:g}',command=[sys.executable,'-u',str(root/'code/scripts/run_segrefiner_texture_pilot.py'),
              'trial','--root',str(root),'--weight',str(weight)]) for weight in weights]
    save_json(root/'queue.json',commands)
    proof={str(p.relative_to(root)):digest(p) for p in sorted((root/'code').rglob('*')) if p.is_file()}
    for name in ('pilot_config.json','split_manifest.json','input_provenance.json','queue.json'):proof[name]=digest(root/name)
    save_json(root/'source_provenance.json',dict(created_at=now(),files=proof))
    save_json(root/'prepared.json',dict(created_at=now(),weights=weights,epochs_per_candidate=epochs,
              train_patches=len(splits['train']),subset_validation_patches=len(splits['val_subset']),full_validation_patches=len(splits['val_full']),test_evaluated=False))
    print(f'Prepared {len(weights)} candidates: {len(splits["train"])} train / {len(splits["val_subset"])} proxy validation / {len(splits["val_full"])} full validation',flush=True)


def consolidate(root):
    settings=json.loads((root/'pilot_config.json').read_text());results=[]
    for weight in settings['texture_weights']:
        path=root/f'texture_{weight:g}'/'summary.json'
        if path.exists():results.append(json.loads(path.read_text()))
    if results:
        reference=results[0]['validation']['coarse']
        for result in results:
            for key in ('iou','ap','ar','valid_pixels','patches'):
                if abs(result['validation']['coarse'][key]-reference[key])>1e-12:raise ValueError('Candidates did not evaluate the same coarse cohort')
    report=dict(updated_at=now(),partial=len(results)<len(settings['texture_weights']),results=results,test_evaluated=False,
                scope='Short validation-only screen; no automatic long run',requested_weights=settings['texture_weights'])
    lines=['# SegRefiner — triagem do peso da textura','',
           f'Candidatos concluídos: {len(results)}/{len(settings["texture_weights"])}. Cada candidato: três épocas, treino completo, validação proxy fixa e confirmação na validação completa.','',
           'Resultados de validação, não de teste. Alpha é o peso em BCE + alpha × textura.','',
           '| Alpha | Época selecionada | IoU (%) | Recall (%) | Precision (%) | AP50 all (%) | AR50 all (%) | GTC |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in results:
        m=r['validation']['refined']
        lines.append(f'| {r["texture_weight"]:g} | {r["best_epoch"]} | '+ ' | '.join(f'{100*m[k]:.3f}' for k in ('iou','recall','precision','ap','ar'))+f' | {m["gtc"]:.5f} |')
    lines+=['','Cada variante contém `validation_full/metrics.json`, probabilidades e máscaras nativas, diagnósticos por patch e a matriz máscara × confiança para AP50.','',
            'Os candidatos são comparados por métricas de validação; losses totais de alphas diferentes não têm a mesma escala. O resultado serve para selecionar uma investigação posterior e não confirma desempenho de um treinamento longo.']
    (root/'README.md').write_text('\n'.join(lines)+'\n');save_json(root/'summary.json',report)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','run','trial','verify'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--weight',type=float)
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if not args.config:parser.error('--config required')
        prepare(root,json.loads(args.config.read_text()));return
    frozen=root/'code/scripts/run_segrefiner_texture_pilot.py'
    if Path(__file__).resolve()!=frozen.resolve():
        command=[sys.executable,str(frozen),args.mode,'--root',str(root)]
        if args.weight is not None:command+=['--weight',str(args.weight)]
        os.execv(sys.executable,command)
    verify(root)
    if args.mode=='run':
        run_stages(root,json.loads((root/'queue.json').read_text()));consolidate(root)
    elif args.mode=='trial':
        if args.weight is None:parser.error('--weight required')
        with exclusive_lock(root/f'texture_{args.weight:g}.lock'):
            run_trial(root,args.weight);consolidate(root)


if __name__=='__main__':main()
