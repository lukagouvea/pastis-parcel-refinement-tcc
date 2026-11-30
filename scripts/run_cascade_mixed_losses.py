#!/usr/bin/env python3
"""Compare GDL and BCE+Edge using the existing dual-producer 80/20 protocol."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from parcel_hrnet.engine import digest, save_json
from parcel_mixed import producer_campaign as audit
from parcel_mixed import producer_training as trainer
from parcel_mixed.producers import PRODUCERS
from scripts.run_cascade_mixed_producers import prepare as prepare_case, verify as verify_case

LOSSES = ('gdl', 'bce_edge')


def build_queue(root):
    root = Path(root)
    jobs = []
    for loss in LOSSES:
        case = root / 'cases' / loss
        script = case / 'code/scripts/run_cascade_mixed_producers.py'
        for mode in ('preflight', 'train'):
            jobs.append(dict(name=f'{mode}_{loss}', command=[sys.executable, '-u', str(script), mode, '--root', str(case)]))
    for loss in LOSSES:
        case = root / 'cases' / loss
        script = case / 'code/scripts/run_cascade_mixed_producers.py'
        for producer in PRODUCERS:
            mode = 'test_' + producer
            jobs.append(dict(name=f'test_{loss}_{producer}', command=[sys.executable, '-u', str(script), mode, '--root', str(case)]))
    script = root / 'cases/gdl/code/scripts/run_cascade_mixed_losses.py'
    jobs.append(dict(name='report', command=[sys.executable, '-u', str(script), 'report', '--root', str(root)]))
    return jobs


def verify(root):
    root = Path(root)
    proof = audit.read(root / 'source_provenance.json')
    for relative, sha in proof['files'].items():
        if digest(root / relative) != sha:
            raise ValueError('Comparison source changed: ' + relative)
    if audit.read(root / 'queue.json') != build_queue(root):
        raise ValueError('Comparison stage order changed')
    settings = audit.read(root / 'config.json')
    if settings['losses'] != list(LOSSES):
        raise ValueError('The requested two loss cases are required')
    baseline = Path(settings['baseline'])
    baseline_proof = digest(baseline / 'source_provenance.json')
    if baseline_proof != proof['baseline_source_sha256']:
        raise ValueError('BCE baseline identity changed')
    reference = None
    for loss in LOSSES:
        case = root / 'cases' / loss
        verify_case(case)
        c = audit.read(case / 'config.json')['training']
        if c['loss'] != loss:
            raise ValueError('Case loss differs from its declared objective')
        comparable = {key: value for key, value in c.items() if key not in ('loss', 'name')}
        if reference is None:
            reference = comparable
        elif comparable != reference:
            raise ValueError('Loss cases must use identical training settings')
        for filename in ('split_manifest.json', 'input_provenance.json', 'test_input_provenance.json'):
            if digest(case / filename) != digest(baseline / filename):
                raise ValueError('Loss cases must use the original split and cached inputs')
    if (root / 'completion.json').exists():
        audit.verify_seal(root, root)
    return settings


def prepare(root, baseline):
    root, baseline = Path(root), Path(baseline)
    settings = dict(baseline=str(baseline), losses=list(LOSSES))
    if (root / 'source_provenance.json').exists():
        if audit.read(root / 'config.json') != settings:
            raise ValueError('Prepared comparison differs')
        verify(root)
        return
    if (root / 'config.json').exists():
        if audit.read(root / 'config.json') != settings:
            raise ValueError('Partial comparison differs')
    elif root.exists() and any(root.iterdir()):
        raise ValueError('New comparison directory must be empty')
    original = audit.verify_campaign(baseline)
    root.mkdir(parents=True, exist_ok=True)
    save_json(root / 'config.json', settings)
    (root / 'cases').mkdir(exist_ok=True)
    for loss in LOSSES:
        request = dict(original['request'], loss=loss)
        prepare_case(root / 'cases' / loss, request)
    save_json(root / 'queue.json', build_queue(root))
    paths = ['config.json', 'queue.json'] + [f'cases/{loss}/source_provenance.json' for loss in LOSSES]
    save_json(root / 'source_provenance.json', dict(
        files={relative: digest(root / relative) for relative in paths},
        baseline_source_sha256=digest(baseline / 'source_provenance.json')))
    verify(root)
    print('PREPARED COMPARISON', settings, flush=True)


def report(root):
    settings = verify(root)
    # Both fits finish before any queued test, and before this report is built.
    for loss in LOSSES:
        trainer.verify_training(root / 'cases' / loss)
    roots = {'bce': Path(settings['baseline'])}
    roots.update({loss: root / 'cases' / loss for loss in LOSSES})
    results = {loss: {producer: trainer.verify_test(case, producer) for producer in PRODUCERS}
               for loss, case in roots.items()}
    save_json(root / 'summary.json', dict(status='completed', tests=results,
        indirect_test_fold_dependency=True, independent_outer_test=False))
    lines = ['# Cascade com coarses reais e sintéticas', '',
        'Comparação de BCE, Generalized Dice binária e BCE + Edge. Treino nos folds 1–3, validação no 4 e teste no 5, com dez bandas.',
        'A mistura usa 80% reais, sorteadas igualmente entre HRNet e U-Net2D, e 20% sintéticas fortes. A BCE de referência é o experimento anterior.',
        'A validação seleciona um checkpoint por loss pela média de IoU e Boundary IoU dos dois produtores. Os testes avaliam todos os casos.',
        'Os datasets OOF existentes têm dependência indireta do fold 5, conforme a reutilização solicitada pelo usuário.', '',
        '| Coarse | Modelo | Época | IoU (%) | Boundary IoU (%) | Precisão (%) | Recall (%) | AP50 (%) | AR50 (%) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    keys = ('iou', 'boundary_iou', 'precision', 'recall', 'ap', 'ar')
    for producer in PRODUCERS:
        coarse = results['bce'][producer]['metrics']['coarse']
        lines.append(f'| {producer} | original | — | ' + ' | '.join(f'{100*coarse[k]:.3f}' for k in keys) + ' |')
        for loss, values in results.items():
            value = values[producer]
            metrics = value['metrics']['refined']
            lines.append(f'| {producer} | {loss} | {value["checkpoint_epoch"]} | ' +
                         ' | '.join(f'{100*metrics[k]:.3f}' for k in keys) + ' |')
    lines += ['', 'AP50 refinado usa confiança própria. Os JSONs incluem a comparação com confiança fixa do produtor.', '',
              '| Coarse | Loss | Pixels alterados | Corrigidos | Erros novos | Saldo |',
              '|---|---|---:|---:|---:|---:|']
    for producer in PRODUCERS:
        for loss, values in results.items():
            counts = values[producer]['metrics']['preservation']
            keys = ('changed_valid_pixels', 'fixed_errors', 'introduced_errors', 'net_errors_removed')
            lines.append(f'| {producer} | {loss} | ' + ' | '.join(str(counts[k]) for k in keys) + ' |')
    (root / 'README.md').write_text('\n'.join(lines) + '\n')
    audit.seal_outputs(root, root, extras=['summary.json', 'README.md'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'verify', 'run', 'report'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == 'prepare':
        if args.baseline is None:
            parser.error('--baseline required')
        prepare(root, args.baseline.resolve())
        return
    frozen = root / 'cases/gdl/code/scripts/run_cascade_mixed_losses.py'
    if Path(__file__).resolve() != frozen.resolve():
        os.execv(sys.executable, [sys.executable, '-u', str(frozen), args.mode, '--root', str(root)])
    verify(root)
    if args.mode == 'run':
        from scripts.run_hrnet import exclusive_lock
        from scripts.run_temporal_median_experiment import run_stages
        with exclusive_lock(root / 'controller.lock'):
            run_stages(root, audit.read(root / 'queue.json'))
    elif args.mode == 'report':
        report(root)


if __name__ == '__main__':
    main()
