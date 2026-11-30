#!/usr/bin/env python3
"""Incorpora a avaliação do SegRefiner à consolidação de parcelas.

Uso: python3 scripts/parcelas/importar_segrefiner.py CAMINHO_DA_CAMPANHA
"""

import argparse
import csv
import json
from collections import defaultdict
from math import fsum, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from agregacao import METRICS, TABLES

CHECKPOINTS = {'selected': 'segrefiner', 'pretrain': 'segrefiner_pretrain'}
PRODUCERS = ('hrnet', 'unet2d', 'neurofuser_cnn')
TEST_PARTITIONS = {1: 5, 2: 1, 3: 2, 4: 3, 5: 4}
COUNTS = {'valid': 'valid_pixels', 'tp': 'tp', 'fp': 'fp', 'fn': 'fn',
          'b_inter': 'boundary_intersection', 'b_union': 'boundary_union',
          'pred_area': 'prediction_area', 'n_pred': 'n_pred_all', 'n_gt': 'n_gt_all'}
SCORES = {'gtc_weighted': 'gtc_weighted', 'ap': 'ap50_all', 'ar': 'ar50_all',
          **{f'{m}_{size}': f'{m}50_{size}' for m in ('ap', 'ar') for size in ('all', 'small', 'medium')}}
EDITS = {'changed': 'changed_valid_pixels', 'fixed': 'fixed_errors', 'introduced': 'introduced_errors'}
SIZE_METRICS = {f'{m}_{size}': (size, f'{m}50') for m in ('ap', 'ar') for size in ('small', 'medium')}


def read_csv(path):
    with path.open(newline='') as source:
        return list(csv.DictReader(source))


def records(campaign):
    for raw in read_csv(campaign / 'metrics_per_patch.csv'):
        pair = {stage: {**{k: int(float(raw[f'{stage}_{v}'])) for k, v in COUNTS.items()},
                        **{k: float(raw[f'{stage}_{v}']) for k, v in SCORES.items()}}
                for stage in ('coarse', 'refined')}
        yield {'split': int(raw['split']), 'test_fold': int(raw['fold']), 'patch_id': int(raw['patch_id']),
               'producer': raw['producer'], 'method': CHECKPOINTS[raw['checkpoint']], **pair['refined'],
               **{k: int(raw[v]) for k, v in EDITS.items()}}, pair['coarse']


def aggregate(rows):
    tp, fp, fn, intersection, union, area, error = (fsum(float(r[field]) for r in rows)
        for field in ('tp', 'fp', 'fn', 'b_inter', 'b_union', 'pred_area', 'gtc_weighted'))
    return dict(iou=tp / max(tp + fp + fn, 1), boundary_iou=intersection / max(union, 1),
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                gtc=error / area if area else float(tp + fn > 0),
                **{m: fsum(float(r[m]) for r in rows) / len(rows) for m in ('ap', 'ar', *SIZE_METRICS)})


def verify(campaign, imported, existing):
    if json.loads((campaign / 'pipeline_status.json').read_text())['phase'] != 'complete':
        raise ValueError('A avaliação precisa estar concluída para os cinco folds.')
    baseline = {(r['producer'], int(r['split']), int(r['patch_id'])): r for r in existing if r['method'] == 'coarse'}
    expected = defaultdict(set)
    for producer, split, patch in baseline:
        expected[producer, split].add(patch)
    expected_groups = {(m, p, s) for m in CHECKPOINTS.values() for p in PRODUCERS for s in TEST_PARTITIONS}
    groups = defaultdict(dict)
    for row, coarse in imported:
        method, producer, split, patch = (row[k] for k in ('method', 'producer', 'split', 'patch_id'))
        key = (method, producer, split)
        if row['test_fold'] != TEST_PARTITIONS[split] or patch in groups[key]:
            raise ValueError(f'Partição incorreta ou patch repetido em {key}/{patch}.')
        original = baseline[producer, split, patch]
        if any(not isfinite(value) for field, value in row.items() if field not in ('method', 'producer')):
            raise ValueError(f'Métrica refinada não finita em {key}/{patch}.')
        if min(row[field] for field in EDITS) < 0 or row['changed'] != row['fixed'] + row['introduced']:
            raise ValueError(f'Contagem de alterações inválida em {key}/{patch}.')
        if any(not isfinite(diff) or abs(diff) > 1e-12
               for diff in (float(original[field]) - value for field, value in coarse.items())):
            raise ValueError(f'Máscara inicial divergente em {key}/{patch}.')
        groups[key][patch] = row
    if groups.keys() != expected_groups:
        raise ValueError('Combinações de origem, fold e checkpoint incompletas.')
    sources, checks = {}, []
    for (method, producer, split), rows in groups.items():
        if rows.keys() != expected[producer, split]:
            raise ValueError(f'Cobertura incorreta em {method}/{producer}/{split}.')
        checkpoint = 'selected' if method == 'segrefiner' else 'pretrain'
        key = f'{method}|split_{split}|{producer}'
        folder = campaign / 'splits' / f'split_{split}' / 'test' / checkpoint / producer / 'evaluation'
        for kind in ('masks', 'probabilities'):
            if {int(p.stem) for p in (folder / kind).glob('*.npy')} != rows.keys():
                raise ValueError(f'Cobertura incorreta em {folder / kind}.')
        report = json.loads((folder / 'metrics.json').read_text())
        differences = {}
        for stage, samples in (('coarse', [baseline[producer, split, patch] for patch in rows]),
                               ('refined', list(rows.values()))):
            values = report[stage]
            if values['patches'] != len(samples):
                raise ValueError(f'Quantidade de patches divergente em {key}/{stage}.')
            measures = aggregate(samples)
            for m in METRICS:
                reported = values[m] if m not in SIZE_METRICS else values['by_size'][SIZE_METRICS[m][0]][SIZE_METRICS[m][1]]
                differences[f'{stage}.{m}'] = abs(measures[m] - reported)
        worst = max(differences, key=differences.get)
        error = differences[worst]
        if any(not isfinite(diff) or diff > 1e-12 for diff in differences.values()):
            raise ValueError(f'Métrica divergente em {key}/{worst}: {error}.')
        sources[key] = str(folder)
        checks.append(dict(source=key, max_abs_diff=error, worst=worst))
    return sources, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campanha', type=Path)
    args = parser.parse_args()
    campaign = args.campanha.resolve()
    shared = TABLES / 'por_patch.csv'
    previous = read_csv(shared)
    existing = [r for r in previous if r['method'] not in CHECKPOINTS.values()]
    imported = list(records(campaign))
    sources, checks = verify(campaign, imported, existing)

    provenance = TABLES / 'fontes.json'
    index = json.loads(provenance.read_text())
    index['found'].update(sources)
    index['missing'] = [r for r in index['missing'] if r['method'] not in CHECKPOINTS.values()]
    verification = TABLES / 'verificacao.json'
    old_checks = json.loads(verification.read_text())['sources']
    checks = [r for r in old_checks if r['source'].split('|')[0] not in CHECKPOINTS.values()] + checks
    with TemporaryDirectory(dir=TABLES) as staging:
        staged = Path(staging)
        with (staged / shared.name).open('w', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=list(previous[0]))
            writer.writeheader()
            writer.writerows(existing)
            writer.writerows(row for row, _ in imported)
        (staged / provenance.name).write_text(json.dumps(index, ensure_ascii=False, indent=1) + '\n')
        summary = dict(max_abs_diff=max(r['max_abs_diff'] for r in checks), sources=checks)
        (staged / verification.name).write_text(json.dumps(summary, indent=1) + '\n')
        for destination in (shared, provenance, verification):
            (staged / destination.name).replace(destination)
    print(f'{len(imported)} registros do SegRefiner em {len(sources)} avaliações verificadas.')


if __name__ == '__main__':
    main()
