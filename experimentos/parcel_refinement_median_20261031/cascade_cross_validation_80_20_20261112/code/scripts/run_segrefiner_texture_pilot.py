#!/usr/bin/env python3
"""Prepare and run paired, validation-only SegRefiner loss ablations."""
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
from parcel_segrefiner.pilot import pilot_split,pilot_candidates,run_trial
from parcel_segrefiner.training import validate_config
from scripts.run_hrnet import exclusive_lock
from scripts.run_temporal_median_experiment import run_stages
from scripts.pilot_dependencies import run_prerequisites,require_trial_prerequisites
from parcel_segrefiner.channel_preflight import source_hashes,tested_config,validate_certificate


def now():return datetime.now(timezone.utc).isoformat()


def verify(root):
    proof=json.loads((root/'source_provenance.json').read_text())
    for relative,expected in proof['files'].items():
        if digest(root/relative)!=expected:raise ValueError(f'Frozen pilot changed: {relative}')
    inputs=json.loads((root/'input_provenance.json').read_text())
    if digest(inputs['initial_checkpoint'])!=inputs['initial_checkpoint_sha256']:raise ValueError('Initial weights changed')
    for relative,expected in inputs['files'].items():
        if digest(Path(inputs['coarse_run'])/relative)!=expected:raise ValueError(f'Pilot input changed: {relative}')
    settings=json.loads((root/'pilot_config.json').read_text())
    if settings.get('channel_preflight'):
        validate_certificate(json.loads((root/'channel_preflight.json').read_text()),
                             tested_config(settings['base_config'],settings),source_hashes(root/'code'))


def prepare(root,settings):
    source=Path(settings['source_training_run']).resolve()
    base=json.loads((source/'config.json').read_text());validate_config(base)
    if json.loads((source/'status.json').read_text())['status']!='completed':raise ValueError('Reference campaign must be complete')
    if base.get('temporal_mode')!='median' or base['initial_stage']!='decoder':raise ValueError('Pilot expects the median decoder baseline')
    candidates=pilot_candidates(settings);epochs=settings['epochs_per_candidate']
    channel_comparison=any('image_channels' in item for item in candidates)
    if channel_comparison:
        if not settings.get('channel_preflight'):raise ValueError('Channel comparison requires a real GPU preflight')
        if {item['name']:item.get('image_channels') for item in candidates}!={'rgb':3,'ten_bands':10}:
            raise ValueError('Paired channel comparison must contain RGB and ten bands')
        if any(item['texture_weight'] or item['tanimoto_weight'] or set(item)-{'name','image_channels','texture_weight','tanimoto_weight'} for item in candidates):
            raise ValueError('Channel pilot uses the same BCE in both variants')
        certificate=json.loads(Path(settings['channel_preflight']).read_text())
        validate_certificate(certificate,tested_config(base,settings),source_hashes(ROOT))
        if certificate['initial_checkpoint_sha256']!=digest(base['initial_checkpoint']):raise ValueError('GPU preflight weights changed')
    if not 1<=epochs<=3 or epochs>=base['min_stage_epochs']:raise ValueError('This initial pilot is capped at three decoder epochs')
    config={**settings,'source_training_run':str(source),'base_config':base}
    if channel_comparison:config['channel_preflight_sha256']=digest(Path(settings['channel_preflight']))
    prerequisites={key:digest(Path(settings[key])/'source_provenance.json') for key in ('after_pilot','gpu_preflight_run') if settings.get(key)}
    if prerequisites:config['prerequisite_provenance']=prerequisites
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
    if channel_comparison:save_json(root/'channel_preflight.json',certificate)
    save_json(root/'input_provenance.json',dict(coarse_run=base['coarse_run'],initial_checkpoint=initial,
              initial_checkpoint_sha256=previous['initial_checkpoint_sha256'],files=files,
              reference_source_sha256=digest(source/'source_provenance.json'),test_arrays_accessed=False))
    commands=[dict(name=item['name'],command=[sys.executable,'-u',str(root/'code/scripts/run_segrefiner_texture_pilot.py'),
              'trial','--root',str(root),'--candidate',item['name']]) for item in candidates]
    save_json(root/'queue.json',commands)
    if prerequisites:
        import hashlib
        save_json(root/'pipeline_status.json',dict(status='queued',stages_sha256=hashlib.sha256(json.dumps(commands,sort_keys=True).encode()).hexdigest(),
                  jobs=[dict(name=c['name'],status='queued') for c in commands],created_at=now()))
    proof={str(p.relative_to(root)):digest(p) for p in sorted((root/'code').rglob('*')) if p.is_file()}
    for name in ('pilot_config.json','split_manifest.json','input_provenance.json','queue.json'):proof[name]=digest(root/name)
    if channel_comparison:proof['channel_preflight.json']=digest(root/'channel_preflight.json')
    save_json(root/'source_provenance.json',dict(created_at=now(),files=proof))
    save_json(root/'prepared.json',dict(created_at=now(),candidates=candidates,epochs_per_candidate=epochs,
              train_patches=len(splits['train']),subset_validation_patches=len(splits['val_subset']),full_validation_patches=len(splits['val_full']),test_evaluated=False))
    print(f'Prepared {len(candidates)} candidates: {len(splits["train"])} train / {len(splits["val_subset"])} proxy validation / {len(splits["val_full"])} full validation',flush=True)


def consolidate(root):
    settings=json.loads((root/'pilot_config.json').read_text());results=[]
    candidates=pilot_candidates(settings)
    for candidate in candidates:
        path=root/candidate['name']/'summary.json'
        if path.exists():results.append(json.loads(path.read_text()))
    if results:
        reference=results[0]['validation']['coarse']
        for result in results:
            for key in ('iou','ap','ar','valid_pixels','patches'):
                if abs(result['validation']['coarse'][key]-reference[key])>1e-12:raise ValueError('Candidates did not evaluate the same coarse cohort')
    report=dict(updated_at=now(),partial=len(results)<len(candidates),results=results,test_evaluated=False,
                scope='Short validation-only screen; no automatic long run',requested_candidates=candidates)
    if 'texture_weights' in settings:report['requested_weights']=settings['texture_weights']
    title='comparação RGB versus dez bandas' if settings.get('channel_preflight') else 'triagem de loss'
    lines=[f'# SegRefiner — {title}','',
           f'Candidatos concluídos: {len(results)}/{len(candidates)}. Cada candidato: {settings["epochs_per_candidate"]} épocas, treino completo, validação proxy fixa e confirmação na validação completa.','',
           'Resultados de validação, não de teste. Pesos e fórmulas estão congelados na configuração de cada candidato.','',
           '| Candidato | Loss | Época selecionada | IoU (%) | Recall (%) | Precision (%) | AP50 all (%) | AR50 all (%) | GTC |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in results:
        m=r['validation']['refined']
        label=r.get('candidate_name',f'texture_{r["texture_weight"]:g}')
        weights=r.get('loss_candidate',dict(texture_weight=r['texture_weight'],tanimoto_weight=r.get('tanimoto_weight',0.)))
        formula=' + '.join(f'{weights.get(key+"_weight",1. if key=="bce" else 0.):g} × {key}' for key in ('bce','texture','tanimoto','dice','boundary','boundary_dice','edge') if weights.get(key+'_weight',1. if key=='bce' else 0.))
        lines.append(f'| {label} | {formula} | {r["best_epoch"]} | '+ ' | '.join(f'{100*m[k]:.3f}' for k in ('iou','recall','precision','ap','ar'))+f' | {m["gtc"]:.5f} |')
    lines+=['','Cada variante contém `validation_full/metrics.json`, probabilidades e máscaras nativas, diagnósticos por patch e a matriz máscara × confiança para AP50.','',
            'Os candidatos são comparados por métricas de validação; losses totais de pesos diferentes não têm a mesma escala. O resultado serve para selecionar uma investigação posterior e não confirma desempenho de um treinamento longo.']
    (root/'README.md').write_text('\n'.join(lines)+'\n');save_json(root/'summary.json',report)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','run','trial','verify'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--weight',type=float)
    parser.add_argument('--candidate')
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':
        if not args.config:parser.error('--config required')
        prepare(root,json.loads(args.config.read_text()));return
    frozen=root/'code/scripts/run_segrefiner_texture_pilot.py'
    if Path(__file__).resolve()!=frozen.resolve():
        command=[sys.executable,str(frozen),args.mode,'--root',str(root)]
        if args.weight is not None:command+=['--weight',str(args.weight)]
        if args.candidate is not None:command+=['--candidate',args.candidate]
        os.execv(sys.executable,command)
    verify(root)
    if args.mode=='run':
        with exclusive_lock(root/'orchestrator.lock'):
            try:run_prerequisites(root)
            except BaseException as error:
                state_path=root/'pipeline_status.json'
                state=json.loads(state_path.read_text()) if state_path.exists() else {}
                state.update(status='failed',phase='prerequisite',error=repr(error),failed_at=now())
                save_json(state_path,state)
                raise
            run_stages(root,json.loads((root/'queue.json').read_text()));consolidate(root)
    elif args.mode=='trial':
        require_trial_prerequisites(root)
        if (args.weight is None)==(args.candidate is None):parser.error('Specify --weight or --candidate')
        name=args.candidate if args.candidate is not None else f'texture_{args.weight:g}'
        if name not in {c['name'] for c in pilot_candidates(json.loads((root/'pilot_config.json').read_text()))}:parser.error('Unprepared candidate')
        with exclusive_lock(root/f'{name}.lock'):
            run_trial(root,args.weight,candidate_name=name);consolidate(root)


if __name__=='__main__':main()
