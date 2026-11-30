#!/usr/bin/env python3
"""Prepare immutable sources; run sequential HRNet folds and validate OOF coverage."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from parcel_hrnet.data import load_rows, PastisDataset, FOLDS,temporal_settings
from parcel_hrnet.engine import save_json, save_array, digest


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def exclusive_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield lock


def freeze(campaign, config):
    campaign.mkdir(parents=True, exist_ok=True)
    if (campaign / 'config.json').exists():
        if json.loads((campaign / 'config.json').read_text()) != config:
            raise ValueError('Campaign already exists with a different configuration')
        return
    code = campaign / 'code'
    for name in ('parcel_hrnet','parcel_segrefiner','scripts','tests','configs'):
        shutil.copytree(ROOT/name,code/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(Path(config.get('architecture_source',ROOT.parent/'HRNet'/'hrnet.py')), code / 'architecture.py')
    save_json(campaign / 'config.json', config)
    save_json(campaign / 'source_provenance.json', dict(created_at=now(),config_sha256=digest(campaign/'config.json'),files={str(p.relative_to(code)): digest(p) for p in sorted(code.rglob('*')) if p.is_file()}))


def verify_sources(campaign):
    proof=json.loads((campaign / 'source_provenance.json').read_text())
    if proof.get('config_sha256') and digest(campaign/'config.json')!=proof['config_sha256']:
        raise ValueError('Frozen HRNet configuration changed')
    files = proof['files']
    for path, expected in files.items():
        if digest(campaign / 'code' / path) != expected:
            raise ValueError(f'Frozen source changed: {path}')


def verify_inputs(campaign):
    campaign = Path(campaign)
    path = campaign / 'inputs' / 'manifest.json'
    expected = json.loads((campaign / 'input_provenance.json').read_text())['manifest_sha256']
    if digest(path) != expected:
        raise ValueError('Input manifest changed')
    manifest = json.loads(path.read_text())
    config=json.loads((campaign/'config.json').read_text()) if (campaign/'config.json').exists() else None
    if config is not None and manifest.get('temporal_mode','first')!=temporal_settings(config):
        raise ValueError('Input cache temporal mode mismatch')
    for row in manifest['rows']:
        for kind, key in [('images', 'image_sha256'), ('targets', 'target_sha256')]:
            if digest(campaign / 'inputs' / kind / f'{row["patch_id"]}.npy') != row[key]:
                raise ValueError(f'Input cache changed: {kind}/{row["patch_id"]}.npy')


def prepare_inputs(campaign, config):
    cache = campaign / 'inputs'
    if (cache / 'manifest.json').exists():
        verify_inputs(campaign)
        return
    rows, missing = load_rows(config['dataset_root'])
    mode=temporal_settings(config)
    ds = PastisDataset(config['dataset_root'], rows, np.zeros(10), np.ones(10),temporal_mode=mode)
    start = time.monotonic()
    histogram = np.zeros(20, dtype=np.int64)
    for i, row in enumerate(rows):
        image, target = ds.raw(row)
        save_array(cache / 'images' / f'{row["patch_id"]}.npy', image)
        save_array(cache / 'targets' / f'{row["patch_id"]}.npy', target)
        histogram += np.bincount(target.ravel(), minlength=20)
        row.update(pixels=int(target.size), sums=image.astype(np.float64).sum(axis=(1, 2)).tolist(),
                   squared_sums=np.square(image.astype(np.float64)).sum(axis=(1, 2)).tolist(),
                   image_sha256=digest(cache / 'images' / f'{row["patch_id"]}.npy'), target_sha256=digest(cache / 'targets' / f'{row["patch_id"]}.npy'))
        if (i + 1) % 250 == 0:
            print(f'Prepared {i+1}/{len(rows)} patches in {time.monotonic()-start:.1f}s', flush=True)
    save_json(cache / 'manifest.json', dict(rows=rows, missing_metadata_ids=missing,temporal_mode=mode,timestamp_index=None if mode=='median' else 0,
              class_pixel_counts={str(i): int(histogram[i]) for i in (0, 1, 2, 19)}, preparation_seconds=time.monotonic()-start))
    save_json(campaign / 'input_provenance.json', dict(manifest_sha256=digest(cache / 'manifest.json')))
    print(f'Prepared {len(rows)} annotated patches; excluded metadata IDs: {missing}', flush=True)


def aggregate(campaign, config, final=False):
    reports = []
    for fold in config['folds']:
        path = campaign / 'test' / f'fold_{fold}' / 'metrics.json'
        if path.exists():
            reports.append(json.loads(path.read_text()))
    result = dict(updated_at=now(), completed_folds=[r['fold'] for r in reports], requested_folds=config['folds'],
                  smoke_test=config.get('max_samples') is not None, folds=reports)
    if reports:
        result['macro_fold_metrics'] = {key: dict(mean=float(np.mean([r['metrics'][key] for r in reports])),
                   std_sample=float(np.std([r['metrics'][key] for r in reports], ddof=1)) if len(reports)>1 else None)
                   for key in ('iou', 'gtc', 'recall', 'precision', 'ap', 'ar')}
    if final:
        from parcel_hrnet.engine import datasets_for
        expected = {}
        for fold in config['folds']:
            datasets, manifest = datasets_for(campaign, config, fold, config.get('max_samples'))
            for row in datasets['test'].rows:
                if row['patch_id'] in expected:
                    raise ValueError('Duplicate OOF patch')
                expected[row['patch_id']] = (fold, row)
        out = campaign / 'coarse' / 'official_out_of_fold'
        actual = {int(p.stem) for p in (out / 'metadata').glob('*.json')}
        if actual != set(expected):
            raise ValueError('OOF coverage mismatch')
        for pid, (fold, row) in expected.items():
            meta = json.loads((out / 'metadata' / f'{pid}.json').read_text())
            if meta['geographic_fold'] not in FOLDS[fold]['test'] or meta['producer_fold'] != fold:
                raise ValueError(f'OOF provenance mismatch {pid}')
            if meta['checkpoint_sha256'] != next(r['checkpoint_sha256'] for r in reports if r['fold']==fold):
                raise ValueError(f'Checkpoint mismatch {pid}')
            for kind, value in meta['artifacts_sha256'].items():
                if digest(out / kind / f'{pid}.npy') != value:
                    raise ValueError(f'Corrupt OOF output {pid} {kind}')
            classes = np.load(out / 'classes' / f'{pid}.npy')
            mask = np.load(out / 'masks' / f'{pid}.npy')
            probs = np.load(out / 'probabilities' / f'{pid}.npy')
            if not np.isin(classes, [0,1,2]).all() or not np.array_equal(mask, classes == 1):
                raise ValueError(f'Invalid class collapse {pid}')
            if probs.shape != (3, *mask.shape) or not np.isfinite(probs).all() or not np.allclose(probs.sum(0), 1, atol=1e-5):
                raise ValueError(f'Invalid probabilities {pid}')
        save_json(campaign / 'coarse' / 'provenance_audit.json', dict(valid=True, patches=len(expected), completed_at=now()))
        result['oof_patches'] = len(expected)
    save_json(campaign / 'results.json', result)


def run_queue(campaign, config):
    verify_sources(campaign)
    verify_inputs(campaign)
    (campaign / 'logs').mkdir(exist_ok=True)
    with exclusive_lock(campaign / 'queue.lock') as lock:
        status = dict(status='running', started_at=now(), pid=os.getpid(), jobs=[dict(fold=f, status='queued') for f in config['folds']])
        child = None
        def interrupted(signum, frame):
            raise KeyboardInterrupt(f'Received signal {signum}')
        signal.signal(signal.SIGTERM, interrupted)
        try:
            for job in status['jobs']:
                fold = job['fold']
                job.update(status='running', started_at=now())
                status.update(current_fold=fold)
                save_json(campaign / 'queue_status.json', status)
                with (campaign / 'logs' / f'fold_{fold}.log').open('a', buffering=1) as stream:
                    child = subprocess.Popen([sys.executable, '-u', str(campaign / 'code/scripts/run_hrnet.py'), 'fold', '--campaign', str(campaign), '--fold', str(fold)],
                                   stdout=stream, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),), env={**os.environ, 'TF_CPP_MIN_LOG_LEVEL': '3'})
                    code = child.wait()
                    if code:
                        raise RuntimeError(f'Fold {fold} exited with status {code}')
                    child = None
                job.update(status='completed', completed_at=now())
                aggregate(campaign, config)
                save_json(campaign / 'queue_status.json', status)
            aggregate(campaign, config, final=True)
            status.update(status='completed', completed_at=now())
        except BaseException as exc:
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            status.update(status='failed', error=repr(exc), failed_at=now())
            for job in status['jobs']:
                if job['status'] == 'running':
                    job['status'] = 'failed'
            raise
        finally:
            save_json(campaign / 'queue_status.json', status)


def benchmark(campaign, config):
    import torch
    from parcel_hrnet.engine import setup, datasets_for, make_model, make_loader, run_epoch, save_checkpoint
    setup(config)
    datasets, _ = datasets_for(campaign, config, 1, 64)
    model = make_model(campaign / 'code/architecture.py').cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    measurements = []
    for index in range(2):
        measurements.append(run_epoch(model, make_loader(datasets['train'], config, True, torch.Generator().manual_seed(index)), config, optimizer)[0])
    val = run_epoch(model, make_loader(datasets['val'], config, False, torch.Generator()), config)[0]
    start = time.monotonic()
    path = campaign / 'benchmark_checkpoint.pt'
    save_checkpoint(path, dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict()))
    checkpoint_seconds = time.monotonic() - start
    # Benchmark temporary checkpoint is no longer needed; remove only our own file.
    path.unlink()
    train_per_patch = measurements[-1]['seconds'] / 64
    val_per_patch = val['seconds'] / 64
    epoch_seconds, total = {}, 0.
    from parcel_hrnet.engine import datasets_for
    for fold in config['folds']:
        data, _ = datasets_for(campaign, config, fold)
        seconds = len(data['train']) * train_per_patch + len(data['val']) * val_per_patch + checkpoint_seconds * 1.5
        epoch_seconds[str(fold)] = seconds
        total += config['epochs'] * seconds + len(data['test']) * val_per_patch * 1.5
    save_json(campaign / 'benchmark.json', dict(created_at=now(), gpu=torch.cuda.get_device_name(),
              peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,
              num_parameters=sum(p.numel() for p in model.parameters()), train_seconds_per_patch=train_per_patch,
              validation_seconds_per_patch=val_per_patch, checkpoint_seconds=checkpoint_seconds,
              estimated_epoch_seconds=epoch_seconds, estimated_total_seconds=total,
              estimate_range_seconds=[total*.85, total*1.3], warmup_measurement=measurements[0], steady_measurement=measurements[1], validation_measurement=val))
    print(json.dumps(dict(estimated_total_hours=total/3600, epoch_seconds=epoch_seconds, memory_gib=torch.cuda.max_memory_allocated()/2**30)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'run', 'fold', 'benchmark', 'aggregate'])
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--fold', type=int)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    if args.mode == 'prepare':
        config = json.loads(args.config.read_text())
        freeze(campaign, config)
        prepare_inputs(campaign, config)
        return
    frozen=campaign/'code/scripts/run_hrnet.py'
    if Path(__file__).resolve()!=frozen.resolve():
        command=[sys.executable,str(frozen),args.mode,'--campaign',str(campaign)]
        if args.fold is not None:command+=['--fold',str(args.fold)]
        os.execv(sys.executable,command)
    config = json.loads((campaign / 'config.json').read_text())
    if args.mode == 'run':
        run_queue(campaign, config)
    elif args.mode == 'benchmark':
        benchmark(campaign, config)
    elif args.mode == 'aggregate':
        aggregate(campaign, config, final=True)
    elif args.mode == 'fold':
        verify_sources(campaign)
        with exclusive_lock(campaign / 'training' / f'fold_{args.fold}' / 'fold.lock'):
            verify_inputs(campaign)
            from parcel_hrnet.engine import train_fold, evaluate_fold
            train_fold(campaign, config, args.fold)
            # Release model/optimizer GPU memory from training before inference.
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
            evaluate_fold(campaign, config, args.fold)


if __name__ == '__main__':
    main()
