"""Agrega as estatísticas por patch com as mesmas regras da avaliação de parcelas."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

TABLES = Path(__file__).resolve().parents[2] / 'tabelas' / 'parcelas'
COUNTS = ('tp', 'fp', 'fn', 'b_inter', 'b_union', 'pred_area', 'gtc_weighted')
PATCH_METRICS = ('ap', 'ar', 'ap_small', 'ar_small', 'ap_medium', 'ar_medium')
EDIT_COUNTS = ('changed', 'fixed', 'introduced')
METRICS = ('iou', 'boundary_iou', 'precision', 'recall', 'gtc', *PATCH_METRICS)


def load():
    groups = defaultdict(list)
    with (TABLES / 'por_patch.csv').open(newline='') as source:
        for row in csv.DictReader(source):
            groups[row['method'], row['producer'], int(row['test_fold'])].append(row)
    fields = ('patch_id', 'valid', *COUNTS, *PATCH_METRICS, *EDIT_COUNTS)
    data = {}
    for key, rows in groups.items():
        rows.sort(key=lambda row: int(row['patch_id']))
        if len({row['patch_id'] for row in rows}) != len(rows):
            raise ValueError(f'Patches repetidos em {key}.')
        data[key] = {field: np.array([float(row[field] or 0) for row in rows]) for field in fields}
    return data


def metrics(block, weights=None):
    valid = block['valid'] > 0
    values = np.column_stack([*(block[key] for key in COUNTS), valid, block['tp'] + block['fn'],
                              *(block[key] * valid for key in PATCH_METRICS)])
    totals = values.sum(axis=0) if weights is None else weights @ values
    tp, fp, fn, b_inter, b_union, area, error, n, target, *patch_sums = np.moveaxis(totals, -1, 0)
    return dict(iou=tp / np.maximum(tp + fp + fn, 1),
                boundary_iou=b_inter / np.maximum(b_union, 1),
                precision=tp / np.maximum(tp + fp, 1), recall=tp / np.maximum(tp + fn, 1),
                gtc=np.where(area > 0, error / np.maximum(area, 1), target > 0),
                **{key: total / np.maximum(n, 1) for key, total in zip(PATCH_METRICS, patch_sums)})


def pixels(block):
    return {field: int(block[field].sum()) for field in EDIT_COUNTS}
