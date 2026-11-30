#!/usr/bin/env python3
"""Agrega os resultados por faixa de IoU inicial e reamostra os blocos do TCC."""

import csv
from collections import Counter

import numpy as np

from agregacao import TABLES, load, metrics
from estatistica_pareada import FOLDS, MAIN, PRODUCER_ORDER, SIGN, draw_weights, units

BANDS = (('0–0,3', 0, .3), ('0,3–0,5', .3, .5), ('0,5–0,6', .5, .6),
         ('0,6–0,7', .6, .7), ('0,7–0,8', .7, .8), ('0,8–1', .8, 1))
METRICS = ('iou', 'boundary_iou', 'gtc', 'ap', 'ar', 'precision', 'recall')


def pool(data, method, producer):
    blocks = [data[method, producer, fold] for fold in FOLDS]
    return {field: np.concatenate([b[field] for b in blocks]) for field in blocks[0]}


def iou_per_patch(sample):
    return sample['tp'] / np.maximum(sample['tp'] + sample['fp'] + sample['fn'], 1)


def analyze(data):
    producers = [p for p in PRODUCER_ORDER if all(('coarse', p, f) in data for f in FOLDS)]
    spatial = units(25, 'area')
    weights, _ = draw_weights(data, lambda f: ('coarse', producers[0], f), 25, 'area', 10000,
                              np.random.default_rng(20261125))
    weights = np.concatenate([weights[f] for f in FOLDS], axis=1)
    reference_ids = pool(data, 'coarse', producers[0])['patch_id']
    for producer in producers:
        coarse = pool(data, 'coarse', producer)
        if not np.array_equal(reference_ids, coarse['patch_id']):
            raise ValueError(f'Patches iniciais diferentes em {producer}.')
        initial_iou = iou_per_patch(coarse)
        for method in MAIN:
            if not all((method, producer, f) in data for f in FOLDS):
                continue
            refined = pool(data, method, producer)
            if not np.array_equal(reference_ids, refined['patch_id']):
                raise ValueError(f'Patches refinados diferentes em {producer}/{method}.')
            iou_delta = iou_per_patch(refined) - initial_iou
            for label, low, high in BANDS:
                selected = (initial_iou >= low) & ((initial_iou < high) if high < 1 else (initial_iou <= 1))
                if not selected.any():
                    continue
                patches = reference_ids[selected]
                band_weights = weights[:, selected]
                band_weights = band_weights[band_weights.sum(axis=1) > 0]
                initial, after = ({k: v[selected] for k, v in stage.items()} for stage in (coarse, refined))
                observed_c, observed_r = metrics(initial), metrics(after)
                sampled_c, sampled_r = metrics(initial, band_weights), metrics(after, band_weights)
                change = iou_delta[selected]
                common = dict(producer=producer, method=method, band=label, band_low=low, band_high=high,
                              patches=len(patches), blocks=len({spatial[int(i)] for i in patches}))
                for metric in METRICS:
                    sign = SIGN.get(metric, 1)
                    ci = np.percentile(sign * (sampled_r[metric] - sampled_c[metric]), (2.5, 97.5))
                    yield dict(**common, metric=metric, coarse=observed_c[metric], refined=observed_r[metric],
                               gain=sign * (observed_r[metric] - observed_c[metric]), ci95_low=ci[0], ci95_high=ci[1],
                               frac_iou_up=np.mean(change > .01), frac_iou_down=np.mean(change < -.01))


def main():
    rows = list(analyze(load()))
    with (TABLES / 'faixas_qualidade.csv').open('w', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Linhas por refinador:', dict(Counter(r['method'] for r in rows)))


if __name__ == '__main__':
    main()
