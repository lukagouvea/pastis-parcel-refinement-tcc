#!/usr/bin/env python3
"""Train the audited synthetic CascadePSP winner, then test its selected weights."""
import argparse
import math
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_cascade_synthetic_counts import read, digest, save_json, now, verify as verify_sources, preflight, validate_preflight


def validate_initial_checkpoint(source):
    settings = read(source/'config.json')
    if digest(settings['initial_checkpoint']) != read(source/'source_provenance.json')['initial_checkpoint_sha256']:
        raise ValueError('Screening initialization checkpoint changed')


def verify_test_completion(root, run):
    proof = read(run/'test/completion.json')
    if (proof.get('valid') is not True or proof['checkpoint_sha256'] != digest(run/'best_model.pth')
            or proof['source_provenance_sha256'] != digest(root/'source_provenance.json')):
        raise ValueError('Final-test completion no longer matches selected weights/source')
    for relative, expected in proof['files'].items():
        if digest(run/'test'/relative) != expected: raise ValueError('Final-test artifact changed: '+relative)


def verify(root, inputs=True):
    verify_sources(root, inputs=inputs)
    settings = read(root/'config.json')
    if settings.get('validation_hrnet_reference'):
        from parcel_cascade.strict_coarse import verify_hrnet_reference, verify_validation_cache
        verify_hrnet_reference(root)
        if (root/'validation_coarse_provenance.json').exists(): verify_validation_cache(root)
    candidate, = read(root/'selection.json')['winners']
    run = root/'full'/candidate['name']
    if (run/'completion.json').exists():
        from parcel_cascade.synthetic import verify_completed
        verify_completed(run, read(run/'summary.json'))
    if (run/'test/completion.json').exists(): verify_test_completion(root, run)
    if (root/'pipeline_status.json').exists():
        jobs = {job['name']:job for job in read(root/'pipeline_status.json')['jobs']}
        for stage, path in [('full',run/'completion.json'), ('test',run/'test/completion.json')]:
            if jobs[stage]['status']=='completed' and not path.exists():
                raise ValueError('Completed stage lost its output audit: '+stage)
    if (root/'summary.json').exists():
        report = read(root/'summary.json')
        if report.get('test_completion_sha256') != digest(run/'test/completion.json'):
            raise ValueError('Final report no longer matches test completion')
        if report['test']['metrics'] != read(run/'test/metrics.json'):
            raise ValueError('Final report metrics changed')


def validate_full_splits(splits):
    ids = {}
    for key, folds in [('train', (1,2,3)), ('val_full', (4,)), ('test', (5,))]:
        rows = splits[key]
        ids[key] = {row['patch_id'] for row in rows}
        if not rows or len(ids[key]) != len(rows) or any(row['fold'] not in folds for row in rows):
            raise ValueError('Invalid geographic split: '+key)
    if any(ids[a] & ids[b] for a,b in [('train','val_full'), ('train','test'), ('val_full','test')]):
        raise ValueError('Geographic splits overlap')
    if splits['val_subset'] != splits['val_full']:
        raise ValueError('Full training must select on the complete validation fold')


def select_source_winner(source, required_count):
    from parcel_cascade.synthetic import synthetic_candidates, verify_completed
    if read(source/'controller_status.json').get('status') != 'completed':
        raise ValueError('Completed source campaign required')
    aggregate = read(source/'summary.json')
    if aggregate.get('partial') is not False or aggregate.get('test_evaluated') is not False:
        raise ValueError('Complete validation-only screening required')
    ranked = []
    for candidate in synthetic_candidates(read(source/'config.json')):
        run = source/'trials'/candidate['name']
        summary = read(run/'summary.json')
        verify_completed(run, summary)
        value = summary['full_ap50_hrnet']
        if (summary.get('test_evaluated') is not False or summary.get('full_training') is not False
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError('Invalid screening result')
        ranked.append((candidate, summary))
    candidate, summary = min(ranked, key=lambda pair: (-pair[1]['full_ap50_hrnet'],
                             -pair[1].get('validation',{}).get('refined',{}).get('iou',0.), pair[0]['name']))
    if candidate['coarses_per_patch'] != required_count or candidate['coarse_source'] != 'synthetic':
        raise ValueError('Screening winner differs from requested synthetic pool')
    return candidate, summary


def prepare(root, request):
    if type(request['full_epochs']) is not int or request['full_epochs'] < 1:
        raise ValueError('Positive full-training epoch budget required')
    if type(request['coarses_per_patch']) is not int or request['coarses_per_patch'] != 4:
        raise ValueError('This campaign requires four synthetic variants per patch')
    if (root/'source_provenance.json').exists():
        if read(root/'config.json')['request'] != request: raise ValueError('Existing campaign differs')
        verify(root)
        return
    if root.exists() and any(root.iterdir()): raise ValueError('Destination must be empty')
    source = Path(request['winner_campaign'])
    verify_sources(source, inputs=False)
    validate_initial_checkpoint(source)
    candidate, winner = select_source_winner(source, request['coarses_per_patch'])
    if candidate['input'] != 'rgb': raise ValueError('The requested screening winner must be RGB')
    previous = read(source/'config.json')
    reference = Path(previous['source_training_run'])
    reference_proof = read(reference/'source_provenance.json')
    if (digest(reference/'config.json') != reference_proof['config_sha256']
            or digest(reference/'split_manifest.json') != reference_proof['split_manifest_sha256']):
        raise ValueError('Reference configuration/split changed')
    base = read(reference/'config.json')
    if (base['splits'] != dict(train=[1,2,3], val=[4], test=[5])
            or base.get('temporal_mode') != 'median' or base['max_samples'] is not None):
        raise ValueError('Complete median geographic reference required')
    original = read(reference/'split_manifest.json')['rows']
    screened = read(source/'split_manifest.json')
    splits = dict(train=screened['train'], val_full=screened['val_full'],
                  val_subset=screened['val_full'], test=original['test'])
    validate_full_splits(splits)
    for key, old in [('train','train'), ('val_full','val')]:
        if {r['patch_id'] for r in splits[key]} != {r['patch_id'] for r in original[old]}:
            raise ValueError('Screening did not use the complete reference split')
    inputs = read(source/'input_provenance.json')['files']
    for relative, expected in inputs.items():
        if digest(Path(previous['coarse_run'])/relative) != expected:
            raise ValueError('Training/validation input changed: '+relative)
    # Only copy existing hashes for fold 5. No test image, mask or target is opened here.
    reference_inputs = read(reference/'input_provenance.json')['files']
    test_files = {}
    for row in splits['test']:
        pid = row['patch_id']
        for relative in (f'inputs/images/{pid}.npy', f'inputs/targets/{pid}.npy',
                         f'coarse/official_out_of_fold/masks/{pid}.npy',
                         f'coarse/official_out_of_fold/probabilities/{pid}.npy',
                         f'coarse/official_out_of_fold/metadata/{pid}.json'):
            test_files[relative] = reference_inputs[relative]
    settings = {key:value for key,value in previous.items() if key not in
                ('request','after_campaign','dependency_source_sha256','dependency_queue_sha256')}
    settings.update(request=request, winner_campaign=str(source), full_epochs=request['full_epochs'],
                    coarse_counts=[4], include_oof_control=False, smoke_test=False,
                    validation_coarse_run=str(root/'validation_cache'),validation_hrnet_reference=True)
    hrnet = Path(previous['coarse_run'])
    hrnet_manifest = hrnet/'training/fold_1/split_manifest.json'
    hrnet_checkpoint = hrnet/'training/fold_1/best_checkpoint.pt'
    hrnet_proof = read(hrnet/'source_provenance.json')
    if digest(hrnet/'code/architecture.py') != hrnet_proof['files']['architecture.py']:
        raise ValueError('HRNet architecture changed')
    if read(hrnet_manifest)['folds'] != dict(train=[1,2,3],val=[4],test=[5]):
        raise ValueError('HRNet fixed geographic split required')
    if digest(hrnet_checkpoint) != read(hrnet/'test/fold_1/metrics.json')['checkpoint_sha256']:
        raise ValueError('Original HRNet fold1 selected checkpoint changed')
    if shutil.disk_usage(root.parent).free < 8*2**30: raise OSError('At least 8 GiB free required')
    root.mkdir(parents=True, exist_ok=True)
    for name in ('parcel_cascade','parcel_segrefiner','parcel_hrnet','scripts','tests','configs'):
        shutil.copytree(ROOT/name, root/'code'/name, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(hrnet/'code/architecture.py', root/'code/architecture_hrnet.py')
    save_json(root/'validation_hrnet_reference.json', dict(checkpoint=str(hrnet_checkpoint),checkpoint_sha256=digest(hrnet_checkpoint),
              architecture=str(root/'code/architecture_hrnet.py'),architecture_sha256=digest(root/'code/architecture_hrnet.py'),
              manifest=str(hrnet_manifest),manifest_sha256=digest(hrnet_manifest),
              epoch=read(hrnet/'training/fold_1/summary.json')['best_epoch'],source_provenance_sha256=digest(hrnet/'source_provenance.json')))
    save_json(root/'config.json', settings)
    save_json(root/'split_manifest.json', splits)
    save_json(root/'input_provenance.json', dict(files=inputs, test_arrays_accessed=False))
    save_json(root/'test_input_provenance.json', dict(files=test_files, arrays_verified_only_at_final_test=True))
    selected_run = source/'trials'/candidate['name']
    save_json(root/'source_selection.json', dict(winner=winner, source_provenance_sha256=digest(source/'source_provenance.json'),
              summary_sha256=digest(selected_run/'summary.json'), completion_sha256=digest(selected_run/'completion.json')))
    save_json(root/'selection.json', dict(winners=[candidate], metric='ap50_hrnet', selected_on_fold=4,
              initialization='original_pretrained', initialization_checkpoint_sha256=digest(settings['initial_checkpoint']),
              source_selection_sha256=digest(root/'source_selection.json')))
    runner = root/'code/scripts/run_cascade_synthetic_full.py'
    queue = [dict(name=name, command=[sys.executable, '-u', str(runner), name, '--root', str(root)])
             for name in ('validation_coarses','preflight','full','test')]
    save_json(root/'queue.json', queue)
    files = {str(path.relative_to(root)):digest(path) for path in (root/'code').rglob('*') if path.is_file()}
    for name in ('config.json','split_manifest.json','input_provenance.json','test_input_provenance.json',
                 'source_selection.json','selection.json','queue.json','validation_hrnet_reference.json'):
        files[name] = digest(root/name)
    save_json(root/'source_provenance.json', dict(files=files, created_at=now(),
              initial_checkpoint_sha256=digest(settings['initial_checkpoint'])))
    samples = len(splits['train'])*settings['exposures_per_patch']
    save_json(root/'prepared.json', dict(candidate=candidate, counts={key:len(splits[key]) for key in ('train','val_full','test')},
              max_epochs=settings['full_epochs'], training_samples_per_epoch=samples,
              batches_per_epoch=math.ceil(samples/settings['training']['batch_size']),
              coarses_per_patch=4, presentations_per_coarse=settings['exposures_per_patch']//4, test_evaluated=False))
    print('Prepared full synthetic CascadePSP:', read(root/'prepared.json'), flush=True)


def finalize_test(root):
    import numpy as np
    from parcel_cascade.data import CascadeDataset
    from parcel_cascade.synthetic import verify_completed, selection_score
    from parcel_segrefiner.synthetic_search import score_full_validation
    settings = read(root/'config.json')
    candidate, = read(root/'selection.json')['winners']
    run = root/'full'/candidate['name']
    training = read(run/'summary.json')
    verify_completed(run, training)
    if (run/'test/completion.json').exists(): verify_test_completion(root, run)
    metrics = read(run/'test/metrics.json')
    audit = read(run/'test/provenance_audit.json')
    if (audit.get('valid') is not True or audit['refiner_checkpoint_sha256'] != training['checkpoint_sha256']
            or audit.get('metrics_sha256') != digest(run/'test/metrics.json')):
        raise ValueError('Final test must audit the selected full checkpoint')
    splits = read(root/'split_manifest.json')
    dataset = CascadeDataset(settings['coarse_run'], splits['test'], candidate['input'])
    scores = score_full_validation(run, dataset, settings['training'], output_name='test')
    if not np.isclose(scores['variants']['1']['all']['ap50'], selection_score(metrics), rtol=0, atol=1e-12):
        raise ValueError('Final HRNet-score AP mismatch')
    save_json(run/'test/score_comparison.json', scores)
    files = {str(path.relative_to(run/'test')):digest(path) for path in (run/'test').rglob('*')
             if path.is_file() and path.name!='completion.json'}
    save_json(run/'test/completion.json', dict(valid=True, checkpoint_sha256=training['checkpoint_sha256'], files=files,
              source_provenance_sha256=digest(root/'source_provenance.json')))
    report = dict(status='completed', candidate=candidate, completed_at=now(), best_epoch=training['best_epoch'],
                  completed_epoch=training['completed_epoch'], counts={key:len(splits[key]) for key in ('train','val_full','test')},
                  checkpoint_sha256=training['checkpoint_sha256'], validation=training['validation'],
                  test=dict(metrics=metrics, ap50_hrnet=selection_score(metrics), score_comparison=scores), test_evaluated=True,
                  test_completion_sha256=digest(run/'test/completion.json'))
    save_json(root/'summary.json', report)
    print('Final test complete:', dict(patches=metrics['patches'], ap50_hrnet=selection_score(metrics),
          ap50_own=metrics['refined']['ap'], iou=metrics['refined']['iou']), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare','verify','run','validation_coarses','preflight','full','test'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == 'prepare':
        if not args.config: parser.error('--config required')
        prepare(root, read(args.config))
        return
    frozen = root/'code/scripts/run_cascade_synthetic_full.py'
    if Path(__file__).resolve() != frozen.resolve():
        os.execv(sys.executable, [sys.executable, '-u', str(frozen), args.mode, '--root', str(root)])
    verify(root)
    if args.mode == 'verify': return
    from scripts.run_hrnet import exclusive_lock
    if args.mode == 'run':
        from scripts.run_temporal_median_experiment import run_stages
        with exclusive_lock(root/'controller.lock'):
            run_stages(root, read(root/'queue.json'))
        return
    with exclusive_lock(root/'gpu_execution.lock'):
        if args.mode == 'validation_coarses':
            from parcel_cascade.strict_coarse import generate_validation_coarses
            generate_validation_coarses(root)
            return
        from parcel_cascade.strict_coarse import verify_validation_cache
        verify_validation_cache(root)
        if args.mode == 'preflight':
            preflight(root)
            return
        validate_preflight(root)
        from parcel_cascade.engine import train_candidate, final_test
        candidate, = read(root/'selection.json')['winners']
        if args.mode == 'full': train_candidate(root, candidate, full=True)
        if args.mode == 'test':
            final_test(root, candidate)
            finalize_test(root)


if __name__ == '__main__': main()
