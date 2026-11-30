#!/usr/bin/env python3
"""Validation-only object-score comparison with frozen synthetic SegRefiner."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from parcel_segrefiner.scoring import compare_patch, summarize_comparison, validate_score_config


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20), b''):
            value.update(block)
    return value.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def verify(root):
    proof = read(root / 'source_provenance.json')
    for name, expected in proof['files'].items():
        if digest(root / name) != expected:
            raise ValueError(f'Frozen scoring experiment changed: {name}')
    for name, expected in proof['external_files'].items():
        if digest(name) != expected:
            raise ValueError(f'Scoring experiment input changed: {name}')
    validate_score_config(read(root / 'validation_manifest.json'), read(root / 'config.json')['alphas'])


def prepare(root, settings):
    if (root / 'source_provenance.json').exists():
        if read(root / 'config.json')['requested_settings'] != settings:
            raise ValueError('Existing scoring experiment has different settings')
        verify(root)
        return
    if root.exists() and any(root.iterdir()):
        raise ValueError('Destination must be empty or already prepared')
    source = Path(settings['source_curriculum_run'])
    synthetic = source / 'synthetic'
    curriculum = read(source / 'curriculum_provenance.json')
    external = {}
    for name, expected in curriculum['files'].items():
        path = source / name
        if digest(path) != expected:
            raise ValueError(f'Original curriculum changed: {name}')
        external[str(path)] = expected
    source_proof = read(synthetic / 'source_provenance.json')
    for name, expected in source_proof['files'].items():
        if digest(synthetic / 'code' / name) != expected:
            raise ValueError(f'Original frozen code changed: {name}')
    config = read(synthetic / 'config.json')
    manifest = read(synthetic / 'split_manifest.json')
    rows = manifest['rows']['val']
    validate_score_config(rows, settings['alphas'])
    if config['max_samples'] is not None or len(rows) != manifest['full_counts']['val']:
        raise ValueError('Full validation is required; smoke/subsets are not accepted')
    if config['splits'] != dict(train=[1,2,3], val=[4], test=[5]) or config.get('training_source') != 'synthetic':
        raise ValueError('Fixed synthetic training/validation protocol required')
    handoff = read(source / 'handoff.json')
    selection = read(synthetic / 'training_summary.json')
    checkpoint = synthetic / 'best_model.pth'
    if (digest(checkpoint) != handoff['initial_checkpoint_sha256']
            or digest(synthetic / 'training_summary.json') != handoff['training_summary_sha256']
            or selection['best_epoch'] != handoff['selected_epoch']):
        raise ValueError('Selected synthetic checkpoint provenance mismatch')
    for path in (checkpoint, source / 'handoff.json', synthetic / 'training_summary.json'):
        external[str(path)] = digest(path)
    inputs = read(synthetic / 'input_provenance.json')['files']
    cache = Path(config['coarse_run'])
    for row in rows:
        pid = row['patch_id']
        names = [f'inputs/{kind}/{pid}.npy' for kind in ('images','targets')]
        names += [f'coarse/official_out_of_fold/{kind}/{pid}.npy' for kind in ('masks','probabilities')]
        names += [f'coarse/official_out_of_fold/metadata/{pid}.json']
        for name in names:
            if digest(cache / name) != inputs[name]:
                raise ValueError(f'Validation input changed: {name}')
            external[str(cache / name)] = inputs[name]
    history = read(synthetic / 'history.json')
    reference = next(row['val'] for row in history if row['epoch'] == selection['best_epoch'])
    external[str(synthetic / 'history.json')] = digest(synthetic / 'history.json')
    root.mkdir(parents=True, exist_ok=True)
    code = root / 'code'
    for name in ('parcel_segrefiner', 'parcel_hrnet'):
        shutil.copytree(synthetic / 'code' / name, code / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(ROOT / 'parcel_segrefiner/scoring.py', code / 'parcel_segrefiner/scoring.py')
    (code / 'scripts').mkdir()
    shutil.copy2(Path(__file__), code / 'scripts' / Path(__file__).name)
    (code / 'tests').mkdir()
    shutil.copy2(ROOT / 'tests/test_segrefiner_scoring.py', code / 'tests/test_segrefiner_scoring.py')
    resolved = dict(requested_settings=settings, alphas=settings['alphas'], base_config=config,
                    checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint), selected_epoch=selection['best_epoch'],
                    bootstrap_repetitions=settings['bootstrap_repetitions'], bootstrap_seed=settings['bootstrap_seed'])
    save_json(root / 'config.json', resolved)
    save_json(root / 'validation_manifest.json', rows)
    save_json(root / 'reference_validation_metrics.json', reference)
    files = {str(path.relative_to(root)):digest(path) for path in code.rglob('*') if path.is_file()}
    for name in ('config.json', 'validation_manifest.json', 'reference_validation_metrics.json'):
        files[name] = digest(root / name)
    save_json(root / 'source_provenance.json', dict(created_at=now(), files=files, external_files=external))
    save_json(root / 'status.json', dict(status='prepared', validation_patches=len(rows), training_started=False, test_evaluated=False))
    print(f'Prepared fixed-mask score comparison: {len(rows)} validation patches, alphas={settings["alphas"]}', flush=True)


def save_prediction(root, pid, mask, probability, signature):
    mask, probability = np.asarray(mask), np.asarray(probability)
    if (mask.ndim != 2 or probability.shape != mask.shape or not np.isfinite(probability).all()
            or np.any((probability < 0) | (probability > 1)) or not np.array_equal(mask, probability >= .5)):
        raise ValueError('Invalid native prediction or changed mask threshold')
    paths = {}
    for kind, value in [('masks', mask.astype(np.uint8)), ('probabilities', probability.astype(np.float32))]:
        path = root / 'validation' / kind / f'{pid}.npy'
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.npy.tmp')
        with temporary.open('wb') as stream:
            np.save(stream, value, allow_pickle=False)
        temporary.replace(path)
        paths[kind] = digest(path)
    save_json(root / 'validation/metadata' / f'{pid}.json', dict(patch_id=pid, geographic_fold=4,
              inference_signature=signature, artifacts_sha256=paths))


def read_prediction(root, pid, signature):
    path = root / 'validation/metadata' / f'{pid}.json'
    if not path.exists():
        return None
    metadata = read(path)
    if metadata['patch_id'] != pid or metadata['geographic_fold'] != 4 or metadata['inference_signature'] != signature:
        raise ValueError('Cached prediction checkpoint/source mismatch')
    arrays = {}
    for kind in ('masks', 'probabilities'):
        path = root / 'validation' / kind / f'{pid}.npy'
        if digest(path) != metadata['artifacts_sha256'][kind]:
            raise ValueError(f'Cached prediction changed: {pid}/{kind}')
        arrays[kind] = np.load(path, allow_pickle=False)
    mask, probability = arrays['masks'], arrays['probabilities']
    if (mask.ndim != 2 or mask.shape != probability.shape or not np.isfinite(probability).all()
            or np.any((probability < 0) | (probability > 1)) or not np.array_equal(mask, probability >= .5)):
        raise ValueError('Invalid cached native prediction')
    return mask.astype(bool), probability


def execute(root):
    import torch
    from parcel_segrefiner.data import SegRefinerDataset
    from parcel_segrefiner.model import SegRefinerLR
    from parcel_segrefiner.metrics import PairedMetrics

    settings = read(root / 'config.json')
    c = settings['base_config']
    rows = read(root / 'validation_manifest.json')
    signature = digest(root / 'source_provenance.json')
    torch.set_num_threads(c['cpu_threads'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset = SegRefinerDataset(c['coarse_run'], rows, False, c['model_size'], c['pad_width'], temporal_mode=c['temporal_mode'])
    model = None
    meter = PairedMetrics(c['boundary_tolerance_pixels'])
    records = []
    changed = valid_pixels = empty = tiny = 0
    start = time.monotonic()
    for index, row in enumerate(rows):
        sample = dataset.native(index)
        pid = row['patch_id']
        cached = read_prediction(root, pid, signature)
        if cached is None:
            if model is None:
                model = SegRefinerLR(settings['checkpoint'], c['device'], c['model_size'], c['pad_width'])
            mask, probability = model.refine(sample['image'], sample['coarse_mask'].numpy(), seed=(c['seed']+pid)%(2**63))
            save_prediction(root, pid, mask, probability, signature)
        else:
            mask, probability = cached
        coarse = sample['coarse_mask'].numpy()
        target = sample['encoded_target']
        cp = sample['coarse_probability']
        meter.update(coarse, mask, target, cp, probability)
        result = compare_patch(coarse, mask, target, cp, probability, settings['alphas'])
        result['patch_id'] = pid
        records.append(result)
        valid = target != 19
        changed += int(((coarse != mask) & valid).sum())
        valid_pixels += int(valid.sum())
        empty += int(not coarse.any())
        tiny += int(0 < int(coarse.sum()) < 512)
        if (index+1)%25 == 0 or index+1 == len(rows):
            save_json(root / 'progress.json', dict(phase='validation', patches=index+1, total=len(rows), seconds=time.monotonic()-start, updated_at=now()))
            print(f'validation {index+1}/{len(rows)} elapsed={time.monotonic()-start:.1f}s', flush=True)
    geometry = meter.compute()
    reference = read(root / 'reference_validation_metrics.json')
    for name in ('coarse', 'refined'):
        for key in ('iou','boundary_iou','precision','recall','gtc','ap','ar'):
            if not np.isclose(geometry[name][key], reference[name][key], rtol=0, atol=1e-8):
                raise ValueError(f'Fixed model differs from original validation: {name}/{key}')
    summary = summarize_comparison(records, settings['alphas'], settings['bootstrap_repetitions'], settings['bootstrap_seed'])
    if not np.isclose(summary['variants']['0']['all']['ap50'], geometry['refined']['ap'], rtol=0, atol=1e-12):
        raise ValueError('Score endpoint differs from the historical metric')
    expected = {row['patch_id'] for row in rows}
    actual = {int(path.stem) for path in (root / 'validation/metadata').glob('*.json')}
    if actual != expected:
        raise ValueError('Validation output coverage mismatch')
    verify(root)
    save_json(root / 'per_patch.json', records)
    flat = []
    for row in records:
        record = dict(patch_id=row['patch_id'], geographic_fold=4, coarse_ap50=row['coarse']['all']['ap50'])
        for alpha, scales in row['variants'].items():
            for scale, values in scales.items():
                for metric in ('ap50','ar50'):
                    record[f'alpha_{alpha}_{scale}_{metric}'] = values[metric]
        flat.append(record)
    with (root / 'per_patch.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader();writer.writerows(flat)
    summary.update(status='completed', completed_at=now(), seconds=time.monotonic()-start,
                   geometry=geometry, checkpoint_sha256=settings['checkpoint_sha256'], synthetic_epoch=settings['selected_epoch'],
                   source_provenance_sha256=signature, training_started=False, test_evaluated=False,
                   changed_valid_pixels=changed, valid_pixels=valid_pixels, changed_fraction=changed/max(valid_pixels,1),
                   empty_masks_kept=empty, nonempty_below_512_refined=tiny, original_validation_reproduced=True)
    save_json(root / 'validation/provenance_audit.json', dict(valid=True, patches=len(expected), checkpoint_sha256=settings['checkpoint_sha256'],
              source_provenance_sha256=signature, metadata_sha256={str(pid):digest(root / f'validation/metadata/{pid}.json') for pid in sorted(expected)}))
    save_json(root / 'summary.json', summary)
    print(json.dumps(dict(selected_alpha=summary['selected_alpha'], coarse_ap50=summary['coarse']['all']['ap50'],
                         variants={alpha:values['all'] for alpha,values in summary['variants'].items()})), flush=True)


def run(root):
    with (root / 'execution.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify(root)
        state = dict(status='running', pid=os.getpid(), started_at=now(), training_started=False, test_evaluated=False)
        save_json(root / 'status.json', state)
        try:
            execute(root)
            state.update(status='completed', completed_at=now())
        except BaseException as error:
            state.update(status='failed', error=repr(error), failed_at=now())
            raise
        finally:
            save_json(root / 'status.json', state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'verify'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == 'prepare':
        if not args.config:
            parser.error('--config required')
        prepare(root, read(args.config))
        return
    frozen = root / 'code/scripts' / Path(__file__).name
    if Path(__file__).resolve() != frozen.resolve():
        os.execv(sys.executable, [sys.executable, str(frozen), args.mode, '--root', str(root)])
    if args.mode == 'verify':
        verify(root)
    else:
        run(root)


if __name__ == '__main__':
    main()
