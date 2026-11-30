#!/usr/bin/env python3
"""CPU sidecar evaluation of completed OOF folds; frozen training is unchanged."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from parcel_hrnet.size_metrics import SCALES, ap_ar_by_size


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def evaluate_fold(campaign, report, fold, manifest_rows, reference):
    summary_path = report / f'fold_{fold}' / 'summary.json'
    fingerprint = sha256(campaign / 'test' / f'fold_{fold}' / 'metrics.json')
    saved = None
    if summary_path.exists():
        saved = json.loads(summary_path.read_text())
        if saved['test_metrics_sha256'] != fingerprint:
            raise ValueError(f'Test result changed after evaluation of fold {fold}')
    split = json.loads((campaign / 'training' / f'fold_{fold}' / 'split_manifest.json').read_text())
    ids = split['patch_ids']['test']
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate test IDs')
    if saved is not None and saved['n_patches'] != len(ids):
        raise ValueError('Test membership changed after size evaluation')
    output = campaign / 'coarse' / 'official_out_of_fold'
    source_hash = sha256(campaign / 'source_provenance.json')
    rows = []
    for pid in ids:
        meta = json.loads((output / 'metadata' / f'{pid}.json').read_text())
        if meta['patch_id'] != pid or meta['producer_fold'] != fold or meta['geographic_fold'] not in split['folds']['test']:
            raise ValueError(f'OOF provenance mismatch for {pid}')
        if any(meta['geographic_fold'] in split['folds'][s] for s in ('train', 'val')):
            raise ValueError(f'Patch {pid} is not held out')
        if meta['checkpoint_sha256'] != reference['checkpoint_sha256'] or meta['source_provenance_sha256'] != source_hash:
            raise ValueError(f'Source/checkpoint mismatch for {pid}')
        for kind in ('masks', 'probabilities'):
            if sha256(output / kind / f'{pid}.npy') != meta['artifacts_sha256'][kind]:
                raise ValueError(f'Changed OOF artifact {pid}/{kind}')
        target_path = campaign / 'inputs' / 'targets' / f'{pid}.npy'
        if sha256(target_path) != manifest_rows[pid]['target_sha256']:
            raise ValueError(f'Changed target {pid}')
        if saved is not None:
            continue
        prediction = np.load(output / 'masks' / f'{pid}.npy', allow_pickle=False)
        probabilities = np.load(output / 'probabilities' / f'{pid}.npy', allow_pickle=False)
        target = np.load(target_path, allow_pickle=False)
        metrics = ap_ar_by_size(prediction, target, probabilities[1])
        for scale, values in metrics.items():
            rows.append(dict(fold=fold, patch_id=pid, scale=scale, **values))
    if saved is not None:
        return saved
    summary = dict(fold=fold, best_epoch=reference['best_epoch'], n_patches=len(ids),
                   test_metrics_sha256=fingerprint, checkpoint_sha256=reference['checkpoint_sha256'], scales={})
    for scale in SCALES:
        selected = [r for r in rows if r['scale'] == scale and r['evaluable']]
        summary['scales'][scale] = dict(
            ap50=float(np.mean([r['ap50'] for r in selected])) if selected else None,
            ar50=float(np.mean([r['ar50'] for r in selected])) if selected else None,
            evaluated_patches=len(selected), n_pred=sum(r['n_pred'] for r in selected),
            n_gt=sum(r['n_gt'] for r in selected),
            patches_without_gt=sum(r['n_gt'] == 0 for r in selected),
            patches_without_predictions=sum(r['n_pred'] == 0 for r in selected))
    # The control must reproduce the frozen all-size result before publishing.
    for old_key, new_key in [('ap', 'ap50'), ('ar', 'ar50')]:
        if not np.isclose(summary['scales']['all'][new_key], reference['metrics'][old_key], rtol=0, atol=1e-12):
            raise ValueError(f'All-size control mismatch for fold {fold}/{old_key}')
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = summary_path.with_name('per_patch.csv')
    temporary = csv_path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)
    from torch.utils.tensorboard import SummaryWriter
    with SummaryWriter(str(campaign / 'tensorboard' / f'fold_{fold}' / 'test_by_size')) as writer:
        for scale, values in summary['scales'].items():
            for key in ('ap50', 'ar50'):
                if values[key] is not None:
                    writer.add_scalar(f'objects/{scale}/{key}', values[key], reference['best_epoch'])
    write_json(summary_path, summary)
    print(f'Fold {fold}: {len(ids)} patches; all-size control OK', flush=True)
    return summary


def update(campaign, report):
    config = json.loads((campaign / 'config.json').read_text())
    input_manifest = campaign / 'inputs' / 'manifest.json'
    if sha256(input_manifest) != json.loads((campaign / 'input_provenance.json').read_text())['manifest_sha256']:
        raise ValueError('Input manifest changed')
    manifest_rows = {r['patch_id']: r for r in json.loads(input_manifest.read_text())['rows']}
    summaries = []
    for fold in config['folds']:
        path = campaign / 'test' / f'fold_{fold}' / 'metrics.json'
        if path.exists():
            summaries.append(evaluate_fold(campaign, report, fold, manifest_rows, json.loads(path.read_text())))
    result = dict(updated_at=datetime.now(timezone.utc).isoformat(), campaign=str(campaign),
                  completed_folds=[s['fold'] for s in summaries], requested_folds=config['folds'],
                  partial=len(summaries) < len(config['folds']), folds=summaries,
                  protocol=dict(area_pixels=SCALES, connectivity=8, match='IoU > 0.5',
                    confidence='mean P(crop) per predicted component', void=19,
                    margin='background in prediction and target', aggregation='mean patches per fold; unweighted mean and sample SD across folds',
                    empty_objects='AP/AR = 0 when either side has no objects; all-void patches excluded'), macro_fold_metrics={})
    lines = ['# HRNet — AP50 e AR50 por tamanho', '',
             f'Folds concluídos: {result["completed_folds"]}. Resultado {"parcial" if result["partial"] else "final"}.', '',
             'Pequeno: 1–1.024 pixels. Médio: 1.025–9.216 pixels. Filtro independente nas predições e referências, após excluir void; margem como background.', '',
             'Componentes com conectividade 8, correspondência IoU > 0,5, confiança média de P(crop). Média por patch dentro de cada fold, incluindo zeros quando não há objetos na faixa; patches totalmente void excluídos.', '',
             '| Fold | Patches | AP50 pequeno (%) | AR50 pequeno (%) | AP50 médio (%) | AR50 médio (%) |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for s in summaries:
        values = [s['scales'][scale][key] for scale in ('small', 'medium') for key in ('ap50', 'ar50')]
        lines.append(f'| {s["fold"]} | {s["n_patches"]} | ' + ' | '.join(f'{100*v:.2f}' if v is not None else 'N/A' for v in values) + ' |')
    if summaries:
        for scale in SCALES:
            result['macro_fold_metrics'][scale] = {}
            for key in ('ap50', 'ar50'):
                values = [s['scales'][scale][key] for s in summaries if s['scales'][scale][key] is not None]
                result['macro_fold_metrics'][scale][key] = dict(mean=float(np.mean(values)) if values else None,
                    std_sample=float(np.std(values, ddof=1)) if len(values) > 1 else None)
        means = [result['macro_fold_metrics'][scale][key]['mean'] for scale in ('small','medium') for key in ('ap50','ar50')]
        lines.append('| **Média entre folds** | — | ' + ' | '.join(f'**{100*v:.2f}**' if v is not None else 'N/A' for v in means) + ' |')
    lines += ['', 'A faixa all foi recalculada como controle e reproduziu AP/AR salvos em cada fold com tolerância absoluta de 1e-12.', '',
              'Os valores médios não são médias condicionadas à existência de objetos na faixa. Consulte os CSVs e contagens de patches sem objetos para interpretar a faixa média.', '',
              'TensorBoard: `fold_<n>/test_by_size`, tags `objects/{all,small,medium}/{ap50,ar50}`.']
    report.mkdir(parents=True, exist_ok=True)
    tmp = report / 'README.md.tmp'
    tmp.write_text('\n'.join(lines) + '\n')
    tmp.replace(report / 'README.md')
    write_json(report / 'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', required=True, type=Path)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--interval', type=int, default=60)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    report = campaign / 'reports' / 'ap_ar_by_size'
    report.mkdir(parents=True, exist_ok=True)
    with (report / 'evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(report / 'monitor.json', dict(pid=os.getpid(), watch=args.watch, started_at=datetime.now(timezone.utc).isoformat(), status='running'))
        try:
            while True:
                result = update(campaign, report)
                status = json.loads((campaign / 'queue_status.json').read_text())['status']
                # A fold may finish between update() and the queue status read.
                if status == 'completed' and result['partial']:
                    result = update(campaign, report)
                    if result['partial']:
                        raise ValueError('Queue completed but some requested fold results are missing')
                if not args.watch or not result['partial'] or status in ('failed', 'completed'):
                    write_json(report / 'monitor.json', dict(pid=os.getpid(), watch=args.watch, status='finished', partial=result['partial'], updated_at=result['updated_at']))
                    break
                time.sleep(max(5, args.interval))
        except BaseException as exc:
            write_json(report / 'monitor.json', dict(pid=os.getpid(), watch=args.watch, status='failed', error=repr(exc), updated_at=datetime.now(timezone.utc).isoformat()))
            raise


if __name__ == '__main__':
    main()
