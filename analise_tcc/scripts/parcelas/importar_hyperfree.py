#!/usr/bin/env python3
"""Incorpora os cinco folds concluídos do SAMRefiner++ HyperFree à avaliação de parcelas."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from importar_segrefiner import COUNTS, EDITS, METRICS, PRODUCERS, SCORES, SIZE_METRICS
from importar_segrefiner import TABLES, TEST_PARTITIONS, aggregate, read_csv

METHODS_BY_MODEL = {
    'HyperFree-B': {'frozen': 'samrefiner_hf_base', 'gt_rank': 'samrefiner_pp_hf'},
    'HyperFree-H': {'frozen': 'samrefiner_hf', 'gt_rank': 'samrefiner_pp_hf_gt'},
}
COMPONENT_COUNTS = COUNTS | {'n_pred': 'predicted_objects8', 'n_gt': 'target_objects8'}
TOLERANCE = 1e-12


def read_json(path):
    return json.loads(path.read_text())


def verify_hashes(folder, files):
    for relative, expected in files.items():
        with (folder / relative).open('rb') as source:
            current = hashlib.file_digest(source, 'sha256').hexdigest()
        if current != expected:
            raise ValueError(f'Arquivo divergente do manifesto: {folder / relative}.')


def convert(raw, stage):
    return ({k: int(float(raw[f'{stage}_{v}'])) for k, v in COMPONENT_COUNTS.items()}
            | {k: float(raw[f'{stage}_{v}']) for k, v in SCORES.items()})


def verify_group(folder, source_rows, baselines):
    if len(source_rows) != len(baselines) or set(source_rows) != set(baselines):
        raise ValueError(f'Patches incompletos em {folder}.')
    for kind in ('masks', 'probabilities'):
        if {int(path.stem) for path in (folder / kind).glob('*.npy')} != set(source_rows):
            raise ValueError(f'Arquivos por patch incompletos em {folder / kind}.')
    verify_hashes(folder, read_json(folder / 'completion.json')['files'])
    json_metrics = read_json(folder / 'summary.json')
    errors = {}
    for stage, rows in (('coarse', list(baselines.values())), ('refined', list(source_rows.values()))):
        reference = json_metrics[stage]
        measures = aggregate(rows)
        if reference['patches'] != len(rows):
            raise ValueError(f'Quantidade de patches divergente em {folder}/{stage}.')
        for metric in METRICS:
            size = SIZE_METRICS.get(metric)
            expected = reference['by_size'][size[0]][size[1]] if size else reference[metric]
            diff = abs(measures[metric] - expected)
            if not isfinite(diff) or diff > TOLERANCE:
                raise ValueError(f'Agregação divergente em {folder}/{stage}/{metric}: {diff}.')
            errors[f'{stage}.{metric}'] = diff
    worst = max(errors, key=errors.get)
    return dict(max_abs_diff=errors[worst], worst=worst)


def import_campaign(campaign, tables):
    # A campanha publica completion.json e, por último, status.json.
    status = read_json(campaign / 'status.json')
    if (status.get('phase'), status.get('completed_splits')) != ('complete', 5):
        raise ValueError('A avaliação requer os cinco folds concluídos.')
    completion = read_json(campaign / 'completion.json')
    if (completion['status'], completion['splits']) != ('completed', 5):
        raise ValueError('Manifesto principal incompleto.')
    verify_hashes(campaign, completion['outputs'])
    config = read_json(campaign / 'config.json')
    model = config['model']
    methods = METHODS_BY_MODEL[model]
    # O braço Huge que ordena pela inicial permanece na saída original da campanha.
    archived = {'coarse_rank'} if model == 'HyperFree-H' else set()
    variants = set(methods) | archived
    if set(config['variants']) | {'frozen'} != variants:
        raise ValueError(f'Variantes da campanha não reconhecidas: {config["variants"]}.')

    patch_csv = tables / 'por_patch.csv'
    previous = read_csv(patch_csv)
    existing = [row for row in previous if row['method'] not in methods.values()]
    baselines = defaultdict(dict)
    for row in existing:
        if row['method'] == 'coarse' and row['producer'] in PRODUCERS:
            baselines[row['producer'], int(row['split'])][int(row['patch_id'])] = row

    imported = defaultdict(dict)
    for raw in read_csv(campaign / 'metrics_per_patch.csv'):
        split, fold, patch = (int(raw[key]) for key in ('split', 'fold', 'patch_id'))
        producer, variant = raw['producer'], raw['variant']
        if variant in archived:
            continue
        method = methods[variant]
        key = variant, producer, split
        if fold != TEST_PARTITIONS[split] or patch in imported[key]:
            raise ValueError(f'Partição incorreta ou patch duplicado em {key}/{patch}.')
        baseline = baselines[producer, split][patch]
        coarse = convert(raw, 'coarse')
        if any(not isfinite(v) or abs(v - float(baseline[k])) > TOLERANCE for k, v in coarse.items()):
            raise ValueError(f'Métricas iniciais divergentes em {key}/{patch}.')
        refined = convert(raw, 'refined')
        edits = {k: int(raw[v]) for k, v in EDITS.items()}
        if not all(isfinite(v) for v in refined.values()):
            raise ValueError(f'Métricas refinadas inválidas em {key}/{patch}.')
        if min(edits.values()) < 0 or edits['changed'] != edits['fixed'] + edits['introduced']:
            raise ValueError(f'Contagens de edição inválidas em {key}/{patch}.')
        imported[key][patch] = dict(split=split, test_fold=fold, patch_id=patch,
                                    producer=producer, method=method, **refined, **edits)

    expected = {(variant, producer, split) for variant in methods for producer in PRODUCERS
                for split in TEST_PARTITIONS}
    if imported.keys() != expected:
        raise ValueError('Folds ou variantes ausentes na exportação.')
    sources, checks = {}, []
    for split in TEST_PARTITIONS:
        split_folder = campaign / 'splits' / f'split_{split}'
        test = split_folder / 'test'
        signed = read_json(test / 'completion.json')
        verify_hashes(split_folder, {'selection.json': signed['selection_sha256']})
        selection = read_json(split_folder / 'selection.json')
        if not selection['test_and_transfer_excluded']:
            raise ValueError(f'Seleção com acesso ao teste em {split_folder}.')
        verify_hashes(test, signed['manifests'])
        for variant, method in methods.items():
            for producer in PRODUCERS:
                folder = test / variant / producer
                key = f'{method}|split_{split}|{producer}'
                sources[key] = str(folder)
                checks.append(dict(source=key, **verify_group(folder, imported[variant, producer, split],
                                                             baselines[producer, split])))

    provenance, verification = (tables / name for name in ('fontes.json', 'verificacao.json'))
    index = read_json(provenance)
    index['found'].update(sources)
    index['missing'] = [row for row in index['missing'] if row['method'] not in methods.values()]
    checks = [row for row in read_json(verification)['sources']
              if row['source'].split('|')[0] not in methods.values()] + checks
    with TemporaryDirectory(dir=tables) as temporary:
        staged = Path(temporary)
        with (staged / patch_csv.name).open('w', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=list(previous[0]))
            writer.writeheader()
            writer.writerows(existing)
            for rows in imported.values():
                writer.writerows(rows.values())
        (staged / provenance.name).write_text(json.dumps(index, ensure_ascii=False, indent=1) + '\n')
        summary = dict(max_abs_diff=max(row['max_abs_diff'] for row in checks), sources=checks)
        (staged / verification.name).write_text(json.dumps(summary, indent=1) + '\n')
        for destination in (patch_csv, provenance, verification):
            (staged / destination.name).replace(destination)
    print(f'{sum(map(len, imported.values()))} registros do HyperFree em {len(sources)} avaliações verificadas.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campanha', type=Path)
    args = parser.parse_args()
    import_campaign(args.campanha.resolve(), TABLES)
