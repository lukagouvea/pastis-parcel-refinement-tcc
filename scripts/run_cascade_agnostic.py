#!/usr/bin/env python3
"""Synthetic-only CascadePSP v2 training and fixed HRNet/U-Net2D fold5 tests."""
import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from parcel_hrnet.engine import digest, save_json
from parcel_cascade import agnostic as a

LABELS = {'HRNet': 'hrnet', 'U-Net2D': 'unet2d'}


def now():
    return datetime.now(timezone.utc).isoformat()


def build_queue(root, artifacts=False):
    runner = root/'code/scripts/run_cascade_agnostic.py'
    names = ['preflight', 'train', 'hrnet', 'unet2d']
    if artifacts:
        names.append('artifacts')
    names.append('summary')
    return [dict(name=name, command=[sys.executable, '-u', str(runner), name, '--root', str(root)])
            for name in names]


def freeze_artifact_templates(root):
    templates = root/'code/artifact_templates'
    templates.mkdir(parents=True)
    source = ROOT/'reports/bce_edge_panel_fold5_20261111'
    panel = (source/'generate_panel.py').read_text()
    old_caption = '10 bandas  |  Treino com 80% coarses reais e 20% sintéticas fortes  |  Mesmo refinador nos dois produtores'
    new_caption = '10 bandas  |  Treino e validação com coarses sintéticas  |  Mesmo refinador nos dois produtores'
    if panel.count(old_caption) != 1:
        raise ValueError('Unexpected panel template caption')
    (templates/'panel.py').write_text(panel.replace(old_caption,new_caption))
    shutil.copy2(source/'generate_metrics.py',templates/'metrics.py')


def prepare(root, request):
    root = Path(root)
    if (root/'source_provenance.json').exists():
        if a.read(root/'config.json')['request'] != request:
            raise ValueError('Existing campaign request differs')
        verify(root)
        return
    if root.exists() and any(root.iterdir()):
        raise ValueError('Destination must be empty')
    from parcel_segrefiner.synthetic_v2 import policy
    from parcel_segrefiner.synthetic_v2_data import verify_bank
    source = Path(request['synthetic_reference'])
    old = a.read(source/'config.json')
    c = request['training'].copy()
    if (c['epochs'] != 60 or c['early_stopping'] or c['batch_size'] != 4
            or c['image_channels'] != 10 or c['synthetic_repeats'] != 4
            or c['synthetic_generator'] != 'model_agnostic_v2'
            or c['synthetic_identity_probability'] != .05
            or set(request['test_references']) != set(LABELS)
            or c.get('loss','bce') not in ('bce','bce_edge')):
        raise ValueError('Production protocol requires 60 epochs, ten bands, four v2 coarses and both tests')
    c.update(coarse_run=old['base_config']['coarse_run'], synthetic_policy=policy(),
             temporal_mode='median', model_size=256, pad_width=20)
    if digest(c['initial_checkpoint']) != request['initial_checkpoint_sha256']:
        raise ValueError('Original pretrained Cascade weights changed')
    splits = a.read(source/'split_manifest.json')
    a.validate_splits(splits)
    if {k: len(v) for k, v in splits.items()} != dict(train=1455, val=482, test=496):
        raise ValueError('Complete PASTIS split required')
    source_proof = a.read(source/'source_provenance.json')
    for name in ('config.json', 'split_manifest.json', 'input_provenance.json', 'test_data_provenance.json'):
        if digest(source/name) != source_proof['files'][name]:
            raise ValueError('Synthetic reference changed: '+name)
    for domain in ('primary', 'stress'):
        verify_bank(source, domain)
    if shutil.disk_usage(root.parent).free < 15*2**30:
        raise OSError('At least 15 GiB free required')
    # Read only already-existing test manifests here; no fold5 arrays are opened.
    references = {}
    for label, path in request['test_references'].items():
        reference = Path(path)
        rc = a.read(reference/'config.json')
        if (rc['coarse_source'] != label or rc['evaluation_fold'] != 5
                or a.read(reference/'status.json')['status'] != 'completed'):
            raise ValueError('Completed pinned fold5 producer reference required')
        names = ('config.json', 'rows.json', 'data_provenance.json', 'source_provenance.json', 'completion.json')
        references[label] = dict(root=str(reference), files={n: digest(reference/n) for n in names})
    root.mkdir(parents=True, exist_ok=True)
    settings = dict(request=request, base_config=c, selection_metric='mean_iou_boundary_iou',
                    validation_seed=old['validation_seed'], stress_seed=old['stress_seed'],
                    validation_identity_probability=.05, test_references=references,
                    artifacts=bool(request.get('artifacts',False)))
    save_json(root/'config.json', settings)
    save_json(root/'split_manifest.json', splits)
    for name in ('input_provenance.json', 'test_data_provenance.json'):
        shutil.copy2(source/name, root/name)
    for name in ('validation_bank', 'stress_bank'):
        shutil.copytree(source/name, root/name)
    for name in ('parcel_cascade', 'parcel_segrefiner', 'parcel_hrnet', 'parcel_unet2d', 'parcel_mixed', 'scripts', 'tests', 'configs'):
        shutil.copytree(ROOT/name, root/'code'/name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    if settings['artifacts']:
        freeze_artifact_templates(root)
    queue = build_queue(root, artifacts=settings['artifacts'])
    save_json(root/'queue.json', queue)
    files = {str(p.relative_to(root)): digest(p) for folder in ('code', 'validation_bank', 'stress_bank')
             for p in (root/folder).rglob('*') if p.is_file()}
    for name in ('config.json', 'split_manifest.json', 'input_provenance.json', 'test_data_provenance.json', 'queue.json'):
        files[name] = digest(root/name)
    save_json(root/'source_provenance.json', dict(files=files, created_at=now(),
        initial_checkpoint_sha256=digest(c['initial_checkpoint']),
        cached_image_manifest_sha256=digest(Path(c['coarse_run'])/'inputs/manifest.json'),
        synthetic_reference=str(source), synthetic_reference_sha256=digest(source/'source_provenance.json')))
    save_json(root/'prepared.json', dict(counts={k: len(v) for k, v in splits.items()}, epochs=60, loss=c.get('loss','bce'),
        training_samples_per_epoch=5820, batches_per_epoch=1455, coarses_per_patch=4,
        selection_metric=settings['selection_metric'], training_source='synthetic', validation_source='synthetic',
        primary_ap_confidence='refiner_own', auxiliary_ap_confidence='original_producer',
        producer_predictions_used_for_training_or_selection=False, test_evaluated=False))
    verify(root)
    print('PREPARED', a.read(root/'prepared.json'), flush=True)


def validate_preflight(root, proof=None):
    proof = a.read(root/'gpu_preflight.json') if proof is None else proof
    if (proof.get('valid') is not True or proof.get('finite') is not True
            or proof['source_provenance_sha256'] != digest(root/'source_provenance.json')
            or proof.get('producer_predictions_accessed') is not False
            or proof.get('loss','bce') != a.read(root/'config.json')['base_config'].get('loss','bce')
            or not math.isfinite(proof['head_update_l1']) or proof['head_update_l1'] <= 0
            or len(proof['extra_band_updates']) != 7
            or any(not math.isfinite(v) or v <= 0 for v in proof['extra_band_updates'])):
        raise ValueError('Finite decoder and seven-band GPU updates required')


def preflight(root):
    import time
    import torch
    from torch.utils.data import DataLoader, Subset
    from parcel_segrefiner.epoch_logging import NullBatchWriter
    if (root/'gpu_preflight.json').exists():
        validate_preflight(root)
        return
    settings = a.verify_campaign(root)
    c = settings['base_config']
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA preflight required')
    a.setup(c)
    data = a.SyntheticCascadeDataset(c['coarse_run'], a.read(root/'split_manifest.json')['train'], c['seed'],train_folds=a.fold_spec(c.get('split_id',1))['train'])
    data.set_epoch(1)
    # One distinct training patch for each element, replica zero, like earlier preflights.
    loader = DataLoader(Subset(data, [4*i for i in range(c['batch_size'])]), batch_size=c['batch_size'], num_workers=0,
                        generator=torch.Generator().manual_seed(c['seed']))
    model = a.build_model(c['initial_checkpoint'], '10bands', 'cuda')
    optimizer = torch.optim.Adam(model.parameters(), lr=c['learning_rate'], weight_decay=c['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=c['amp'], init_scale=1024.)
    criterion = a.CascadeLoss(c.get('loss','bce')).cuda()
    conv = model.feats.conv1
    extra_indices = [i for i in range(10) if i not in (2, 1, 0)]
    before_extra = conv.weight[:, extra_indices].detach().clone()
    before_head = model.final_21.weight.detach().clone()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    optimization, _ = a.train_epoch(model, loader, optimizer, scaler, criterion, c, NullBatchWriter(), 0)
    torch.cuda.synchronize()
    step_seconds = time.monotonic()-started
    validation = a.FixedSyntheticCascade(root)
    validation.rows = validation.rows[:1]
    validation.patch_ids = validation.patch_ids[:1]
    metrics = a.evaluate(model, validation, criterion, c)
    proof = dict(valid=True, loss=c.get('loss','bce'), finite=all(torch.isfinite(p).all().item() for p in model.parameters()),
        source_provenance_sha256=digest(root/'source_provenance.json'),
        head_update_l1=float((model.final_21.weight-before_head).detach().abs().sum()),
        extra_band_updates=(conv.weight[:, extra_indices]-before_extra).detach().abs().sum((0, 2, 3)).cpu().tolist(),
        optimization=optimization, batch_seconds=step_seconds, validation_patch_seconds=metrics['seconds'],
        peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,
        producer_predictions_accessed=False, test_evaluated=False)
    validate_preflight(root, proof)
    save_json(root/'gpu_preflight.json', proof)
    print('PREFLIGHT', proof, flush=True)


def audit_test_reference(root, label):
    """Reuse original, already audited exports without using their test scores."""
    from scripts import evaluate_segrefiner_hrnet as shared
    from scripts import evaluate_segrefiner_unet2d as unet
    reference = a.read(root/'config.json')['test_references'][label]
    source = Path(reference['root'])
    for name, sha in reference['files'].items():
        if digest(source/name) != sha:
            raise ValueError('Pinned test reference changed: '+name)
    if label == 'U-Net2D':
        unet.verify(source)
    shared.verify_outputs(source, producer=label)
    rows = a.read(root/'split_manifest.json')['test']
    if a.read(source/'rows.json') != rows:
        raise ValueError('Producer must use exactly the same ordered fold5 IDs')
    c = a.read(source/'config.json')
    cache = Path(c['coarse_run'])
    proof = a.read(source/'data_provenance.json')
    expected = a.read(root/'test_data_provenance.json')['files']
    if set(expected) != {f'inputs/{kind}/{r["patch_id"]}.npy' for r in rows for kind in ('images', 'targets')}:
        raise ValueError('Only exact fold5 images/targets may enter test provenance')
    for relative, sha in expected.items():
        if proof['files'].get(relative) != sha or digest(cache/relative) != sha:
            raise ValueError('Producer test image/target differs from shared source')
    return cache, proof


def verify_evaluation(root, label):
    training = a.verify_training(root)
    run = root/'test'/LABELS[label]
    proof = a.read(run/'completion.json')
    if (proof['checkpoint_sha256'] != training['best_checkpoint_sha256']
            or proof['source_provenance_sha256'] != digest(root/'source_provenance.json')):
        raise ValueError('Test checkpoint/source differs from synthetic selection')
    for relative, sha in proof['files'].items():
        if digest(run/relative) != sha:
            raise ValueError('Test artifact changed: '+relative)
    data = a.read(run/'data_provenance.json')
    for relative, sha in data['files'].items():
        if digest(Path(data['coarse_run'])/relative) != sha:
            raise ValueError('Test input changed: '+relative)
    result = a.read(run/'summary.json')
    rows = a.read(root/'split_manifest.json')['test']
    if (result['checkpoint_sha256'] != training['best_checkpoint_sha256'] or result['coarse_source'] != label
            or result.get('loss','bce') != a.read(root/'config.json')['base_config'].get('loss','bce')
            or result['patches'] != len(rows) or result['checkpoint_epoch'] != training['best_epoch']):
        raise ValueError('Test summary identity changed')
    return result


def evaluate_producer(root, label):
    import torch
    from parcel_cascade.data import CascadeDataset
    from parcel_segrefiner.synthetic_search import score_full_validation
    if label not in LABELS:
        raise ValueError('Unknown producer')
    training = a.verify_training(root)  # Must precede every test reference/array access.
    if (root/'test'/LABELS[label]/'completion.json').exists():
        return verify_evaluation(root, label)
    cache, proof = audit_test_reference(root, label)
    run = root/'test'/LABELS[label]
    run.mkdir(parents=True, exist_ok=True)
    save_json(run/'data_provenance.json', dict(coarse_run=str(cache), **proof))
    c = a.read(root/'config.json')['base_config']
    a.setup(c)
    model = a.build_model(c['initial_checkpoint'], '10bands', c['device'])
    model.load_state_dict(torch.load(root/'training/best_model.pth', map_location='cpu', weights_only=True), strict=True)
    rows = a.read(root/'split_manifest.json')['test']
    dataset = CascadeDataset(cache, rows, '10bands')
    metrics = a.evaluate(model, dataset, a.CascadeLoss(c.get('loss','bce')).to(c['device']), c,
                         epoch=training['best_epoch'], output=run/'evaluation')
    scores = score_full_validation(run, dataset, c, output_name='evaluation')
    scores.pop('selected_alpha', None)
    scores['selection'] = f'No test selection; own confidence primary, {label} confidence fixed auxiliary'
    if not np.isclose(scores['variants']['0']['all']['ap50'], metrics['refined']['ap'], rtol=0, atol=1e-12):
        raise ValueError('Own-confidence AP mismatch')
    ids = {r['patch_id'] for r in rows}
    for kind in ('masks', 'probabilities', 'metadata'):
        paths = list((run/'evaluation'/kind).glob('*'))
        if {int(p.stem) for p in paths} != ids:
            raise ValueError('Test export coverage mismatch')
    for pid in ids:
        mask = np.load(run/f'evaluation/masks/{pid}.npy', allow_pickle=False)
        p = np.load(run/f'evaluation/probabilities/{pid}.npy', allow_pickle=False)
        if not np.array_equal(mask, p >= .5) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError('Invalid output probability/mask')
    result = dict(status='completed', loss=c.get('loss','bce'), patches=len(rows), evaluation_fold=5, coarse_source=label,
        checkpoint_epoch=training['best_epoch'], checkpoint_sha256=training['best_checkpoint_sha256'],
        metrics=metrics, score_comparison=scores, primary_ap50_own=metrics['refined']['ap'],
        auxiliary_ap50_coarse=scores['variants']['1']['all']['ap50'], training_performed=False, completed_at=now())
    save_json(run/'summary.json', result)
    # Recheck the selected weights and frozen source after inference before sealing.
    a.verify_training(root)
    files = {str(p.relative_to(run)): digest(p) for p in (run/'evaluation').rglob('*') if p.is_file()}
    for name in ('summary.json', 'data_provenance.json'):
        files[name] = digest(run/name)
    save_json(run/'completion.json', dict(files=files, checkpoint_sha256=training['best_checkpoint_sha256'],
        source_provenance_sha256=digest(root/'source_provenance.json')))
    print('TEST RESULT', label, {k: metrics['refined'][k] for k in ('iou', 'boundary_iou', 'ap', 'ar')}, flush=True)
    return result


def summarize(root):
    training = a.verify_training(root)
    results = {label: verify_evaluation(root, label) for label in LABELS}
    artifacts = None
    if a.read(root/'config.json').get('artifacts',False):
        from scripts.cascade_synthetic_artifacts import verify_artifacts
        artifacts = verify_artifacts(root)
    summary = dict(status='completed', model='CascadePSP', image_channels=10, training_source='synthetic',
        validation_source='synthetic', loss=training.get('loss','bce'), training=training, tests=results,
        artifacts=artifacts, test_evaluated=True, completed_at=now())
    save_json(root/'summary.json', summary)
    lines = ['# CascadePSP sintético v2: HRNet e U-Net2D', '',
             f'Loss {training.get("loss","bce")}; 60 épocas; checkpoint selecionado na época {training["best_epoch"]} somente por validação sintética.', '',
             '| Produtor | Métrica (%) | Coarse original | + CascadePSP | Diferença (p.p.) |', '|---|---|---:|---:|---:|']
    for label, result in results.items():
        m = result['metrics']
        for title, key in [('IoU', 'iou'), ('Boundary IoU', 'boundary_iou'), ('Precisão', 'precision'), ('Recall', 'recall'), ('AP50 próprio', 'ap'), ('AR50', 'ar')]:
            before, after = 100*m['coarse'][key], 100*m['refined'][key]
            lines.append(f'| {label} | {title} | {before:.3f} | {after:.3f} | {after-before:+.3f} |')
        before, after = 100*m['coarse']['ap'], 100*result['auxiliary_ap50_coarse']
        lines.append(f'| {label} | AP50 confiança original (auxiliar) | {before:.3f} | {after:.3f} | {after-before:+.3f} |')
    lines += ['', 'Os dois testes usam exatamente os mesmos pesos; não houve ajuste ou seleção pelo fold5.',
              f'Checkpoint SHA256: `{training["best_checkpoint_sha256"]}`.']
    if artifacts:
        lines += ['', '[Tabelas e painéis em PDF](visuals/paineis_e_metricas.pdf)',
                  '[Painel completo](visuals/painel_completo.png) · [Ampliações](visuals/painel_ampliado.png) · [Tabela](visuals/tabela_metricas.png)']
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    save_json(root/'comparison_completion.json', dict(files={name: digest(root/name) for name in ('summary.json', 'README.md')},
        source_provenance_sha256=digest(root/'source_provenance.json')))
    return summary


def verify(root):
    a.verify_campaign(root)
    if (root/'training/completion.json').exists():
        a.verify_training(root)
    if (root/'gpu_preflight.json').exists():
        validate_preflight(root)
    for label, folder in LABELS.items():
        if (root/'test'/folder/'completion.json').exists():
            verify_evaluation(root, label)
    if (root/'comparison_completion.json').exists():
        proof = a.read(root/'comparison_completion.json')
        if proof['source_provenance_sha256'] != digest(root/'source_provenance.json'):
            raise ValueError('Comparison source changed')
        for name, sha in proof['files'].items():
            if digest(root/name) != sha:
                raise ValueError('Comparison changed: '+name)
    if (root/'visuals/completion.json').exists():
        from scripts.cascade_synthetic_artifacts import verify_artifacts
        verify_artifacts(root)
    if (root/'pipeline_status.json').exists():
        expected = dict(preflight='gpu_preflight.json', train='training/completion.json',
                        hrnet='test/hrnet/completion.json', unet2d='test/unet2d/completion.json',
                        artifacts='visuals/completion.json', summary='comparison_completion.json')
        for job in a.read(root/'pipeline_status.json')['jobs']:
            if job['status'] == 'completed' and not (root/expected[job['name']]).exists():
                raise ValueError('Completed pipeline stage lost its certificate')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'verify', 'preflight', 'train', 'hrnet', 'unet2d', 'artifacts', 'summary'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == 'prepare':
        if args.config is None:
            parser.error('--config required')
        prepare(root, a.read(args.config))
        return
    script = root/'code/scripts/run_cascade_agnostic.py'
    if Path(__file__).resolve() != script.resolve():
        os.execv(sys.executable, [sys.executable, '-u', str(script), args.mode, '--root', str(root)])
    verify(root)
    if args.mode == 'verify':
        return
    from scripts.run_hrnet import exclusive_lock
    if args.mode == 'run':
        from scripts.run_temporal_median_experiment import run_stages
        with exclusive_lock(root/'controller.lock'):
            run_stages(root, a.read(root/'queue.json'))
        return
    with exclusive_lock(root/'gpu_execution.lock'):
        if args.mode == 'preflight':
            preflight(root)
            return
        validate_preflight(root)
        if args.mode == 'train':
            a.train(root)
        elif args.mode in ('hrnet', 'unet2d'):
            evaluate_producer(root, 'HRNet' if args.mode == 'hrnet' else 'U-Net2D')
        elif args.mode == 'summary':
            summarize(root)
        elif args.mode == 'artifacts':
            from scripts.cascade_synthetic_artifacts import generate_artifacts
            generate_artifacts(root)


if __name__ == '__main__':
    main()
