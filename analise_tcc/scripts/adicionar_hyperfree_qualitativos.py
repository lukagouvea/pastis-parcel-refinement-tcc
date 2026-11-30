#!/usr/bin/env python3
"""Acrescenta a coluna do SAMRefiner++ HyperFree às duas figuras qualitativas."""

import argparse
import csv
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from renderizar_svg import svg_to_pdf

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / 'figuras' / 'complementares'
ORIGINS = {
    'hrnet': 'hrnet_median_oof_20261031',
    'neurofuser_cnn': 'neurofuser_cnn_cross_validation_20261115',
}


def pixel_path(mask):
    rows = np.pad(mask, ((0, 0), (1, 1)))
    rectangles = []
    for y, row in enumerate(rows):
        edges = np.flatnonzero(row[:-1] != row[1:])
        rectangles.extend(f'M{a} {y}h{b - a}v1H{a}z' for a, b in edges.reshape(-1, 2))
    return ''.join(rectangles)


def add_column(source, samples, column_name='SAMRefiner++ HF'):
    if '<!-- HyperFree -->' in source:
        source = re.sub(r'<!-- HyperFree -->.*?<!-- /HyperFree -->\n', '', source, flags=re.S)
    svg = ET.fromstring(source)

    def element(identifier):
        return svg.find(f".//*[@id='{identifier}']")

    title, neighbor = (element(f'text_{i}')[0] for i in (6, 5))
    offset = float(title.get('x')) - float(neighbor.get('x'))
    width = 453.6 + offset
    source = re.sub(r'width="[\d.]+pt" height="375.12pt" viewBox="0 0 [\d.]+ 375.12"',
                    f'width="{width:.6f}pt" height="375.12pt" viewBox="0 0 {width:.6f} 375.12"', source,
                    count=1)
    label_x = float(title.get('x')) + offset
    styles = [element(f'patch_{i}')[0].get('style') for i in range(77, 84)]
    column = ['<!-- HyperFree -->',
              f'<text x="{label_x}" y="{title.get("y")}" style="{title.get("style")}">{column_name}</text>']
    for row_index, (target, initial, refined, scores) in enumerate(samples):
        assert initial.shape == refined.shape == target.shape == (128, 128)
        template = element(f'axes_{5 * (row_index + 1)}')[0][0]
        x0, y1, x1, _, _, y0, *_ = map(float, re.findall(r'[\d.]+', template.get('d')))
        scale = (x1 - x0) / target.shape[1]
        assert abs(y1 - y0 - scale * target.shape[0]) < 1e-8
        valid = target != 19
        positive = target == 1
        changed = valid & (initial != refined)
        corrected = changed & (refined == positive)
        introduced = changed & (refined != positive)
        for field, mask in (('changed_valid_pixels', changed), ('fixed_errors', corrected),
                            ('introduced_errors', introduced)):
            assert np.count_nonzero(mask) == int(scores[field]), (scores['patch_id'], field)
        same = valid & ~changed
        layers = (same & positive & initial, same & ~positive & initial, same & positive & ~initial,
                  ~valid, corrected, introduced)
        column += [f'<g transform="translate({x0 + offset} {y0}) scale({scale:.8f})">',
                   f'<rect width="128" height="128" style="{styles[0]}"/>']
        column.extend(f'<path d="{path}" style="{style}"/>' for layer, style in zip(layers, styles[1:])
                      if (path := pixel_path(layer)))
        column.append('</g>')
        template_text = element(f'text_{9 + 4 * row_index}')[0]
        iou, biou = (f'{100 * float(scores[k]):.1f}'.replace('.', ',')
                     for k in ('refined_iou', 'refined_boundary_iou'))
        column.append(f'<text x="{label_x}" y="{template_text.get("y")}" style="{template_text.get("style")}">'
                      f'IoU {iou} · BIoU {biou}</text>')
    column.append('<!-- /HyperFree -->')
    return source.replace('</svg>', '\n'.join(column) + '\n</svg>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campanha', type=Path)
    campaign = parser.parse_args().campanha.resolve()
    config_path = campaign / 'config.json'
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    if config.get('model') == 'HyperFree-B':
        variant, column_name = 'gt_rank', 'SAMRefiner++ HF-B'
    else:
        variant, column_name = 'coarse_rank', 'SAMRefiner++ HF'
    if variant not in config.get('variants', [variant]):
        parser.error(f'O braço {variant} não consta da configuração de {campaign}.')

    with (ROOT / 'tabelas' / 'parcelas' / 'qualitativo_patches.csv').open(newline='') as file:
        patches = list(csv.DictReader(file))
    sample_ids = {(r['patch_id'], r['split']) for r in patches}
    with (campaign / 'metrics_per_patch.csv').open(newline='') as file:
        metrics = {(r['producer'], r['patch_id'], r['split']): r for r in csv.DictReader(file)
                   if r['variant'] == variant and (r['patch_id'], r['split']) in sample_ids}
    targets = campaign.parent / ORIGINS['hrnet'] / 'inputs' / 'targets'
    for producer, experiment in ORIGINS.items():
        coarse = campaign.parent / experiment / 'coarse' / 'official_out_of_fold' / 'masks'
        samples = []
        for row in patches:
            patch, split = row['patch_id'], row['split']
            fine = campaign / 'splits' / f'split_{split}' / 'test' / variant / producer / 'masks'
            arrays = np.load(targets / f'{patch}.npy'), np.load(coarse / f'{patch}.npy').astype(bool), \
                np.load(fine / f'{patch}.npy').astype(bool)
            samples.append((*arrays, metrics[producer, patch, split]))
        svg = FIGURES / f'qualitativo_{producer}.svg'
        svg.write_text(add_column(svg.read_text(), samples, column_name))
        svg_to_pdf(svg, svg.with_suffix('.pdf'))
        print(f'Coluna do HyperFree validada nos três patches de {producer}.')


if __name__ == '__main__':
    main()
