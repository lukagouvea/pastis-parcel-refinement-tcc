#!/usr/bin/env python3
"""Freeze and run SegRefiner synthetic pretraining followed by real OOF tuning."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from parcel_hrnet.engine import digest, save_json
from parcel_segrefiner.curriculum import stage_configs, prepare_handoff
from scripts.run_segrefiner_hrnet import prepare as prepare_stage, verify as verify_stage, audit_test
from scripts.run_hrnet import exclusive_lock
from scripts.run_temporal_median_experiment import run_stages


def read(path):
    return json.loads(Path(path).read_text())


def verify(root):
    proof = read(root / 'curriculum_provenance.json')
    for name, expected in proof['files'].items():
        if digest(root / name) != expected:
            raise ValueError(f'Frozen curriculum changed: {name}')
    settings = read(root / 'curriculum_config.json')
    synthetic, finetune = stage_configs(root, settings)
    if read(root / 'synthetic/config.json') != synthetic:
        raise ValueError('Synthetic configuration differs from curriculum')
    verify_stage(root / 'synthetic', synthetic)
    if (root / 'handoff.json').exists():
        handoff = read(root / 'handoff.json')
        if digest(handoff['initial_checkpoint']) != handoff['initial_checkpoint_sha256']:
            raise ValueError('Selected synthetic checkpoint changed')
        if digest(root / 'synthetic/training_summary.json') != handoff['training_summary_sha256']:
            raise ValueError('Synthetic selection summary changed')
    if (root / 'oof').exists():
        if not (root / 'handoff.json').exists():
            raise ValueError('OOF stage requires a recorded checkpoint handoff')
        if read(root / 'oof/config.json') != finetune:
            raise ValueError('OOF configuration differs from curriculum')
        verify_stage(root / 'oof', finetune)
        if (root / 'oof/test/metrics.json').exists():
            audit_test(root / 'oof')


def prepare(root, settings):
    root = Path(root).resolve()
    synthetic, _ = stage_configs(root, settings)
    if (root / 'curriculum_provenance.json').exists():
        if read(root / 'curriculum_config.json') != settings:
            raise ValueError('Existing curriculum has a different configuration')
        verify(root)
        return
    # A failed/incomplete preparation must not silently freeze a partial snapshot.
    if root.exists() and any(root.iterdir()):
        raise ValueError('Curriculum destination must be empty or already prepared')
    root.mkdir(parents=True, exist_ok=True)
    prepare_stage(root / 'synthetic', synthetic)
    runner = root / 'synthetic/code/scripts'
    queue = [
        dict(name='synthetic_pretraining', command=[sys.executable, '-u', str(runner / 'run_segrefiner_hrnet.py'),
                                                  'train', '--run', str(root / 'synthetic')]),
        dict(name='prepare_oof_finetuning', command=[sys.executable, '-u', str(runner / 'run_segrefiner_curriculum.py'),
                                                   'handoff', '--root', str(root)]),
        dict(name='oof_finetuning_and_test', command=[sys.executable, '-u', str(root / 'oof/code/scripts/run_segrefiner_hrnet.py'),
                                                   'run', '--run', str(root / 'oof')]),
    ]
    save_json(root / 'curriculum_config.json', settings)
    save_json(root / 'queue.json', queue)
    names = ('curriculum_config.json', 'queue.json', 'synthetic/config.json',
             'synthetic/split_manifest.json', 'synthetic/source_provenance.json', 'synthetic/input_provenance.json')
    save_json(root / 'curriculum_provenance.json', dict(files={name:digest(root / name) for name in names}))
    save_json(root / 'status.json', dict(status='prepared', production_training_started=False,
                                       stages=['synthetic', 'oof'], test_evaluated=False))
    print(f'Curriculum frozen at {root}; no training started', flush=True)


def handoff(root):
    with exclusive_lock(root / 'handoff.lock'):
        settings = read(root / 'curriculum_config.json')
        prepare_handoff(root, settings)
        config = read(root / 'oof_config.json')
        prepare_stage(root / 'oof', config)
        for name in ('rows', 'folds', 'used_counts'):
            if read(root / 'synthetic/split_manifest.json')[name] != read(root / 'oof/split_manifest.json')[name]:
                raise ValueError('Both stages must use identical geographic patches')


def run(root):
    run_stages(root, read(root / 'queue.json'))
    verify(root)
    provenance = read(root / 'handoff.json')
    synthetic = read(root / 'synthetic/training_summary.json')
    oof = read(root / 'oof/training_summary.json')
    if oof['initial_checkpoint_sha256'] != provenance['initial_checkpoint_sha256']:
        raise ValueError('OOF training did not initialize from the selected synthetic weights')
    save_json(root / 'summary.json', dict(status='completed', synthetic=synthetic, oof=oof,
                                         handoff=provenance, test_evaluated=True,
                                         test_metrics=str(root / 'oof/test/metrics.json')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'verify', 'handoff', 'run'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == 'prepare':
        if not args.config:
            parser.error('--config required for prepare')
        prepare(root, read(args.config))
        return
    frozen = root / 'synthetic/code/scripts/run_segrefiner_curriculum.py'
    if Path(__file__).resolve() != frozen.resolve():
        os.execv(sys.executable, [sys.executable, str(frozen), args.mode, '--root', str(root)])
    verify(root)
    if args.mode == 'handoff':
        handoff(root)
    elif args.mode == 'run':
        run(root)


if __name__ == '__main__':
    main()
