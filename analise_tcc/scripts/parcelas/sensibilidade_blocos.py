#!/usr/bin/env python3
"""Sensibilidade dos intervalos bootstrap à unidade de reamostragem (Apêndice C).

Repete estatistica_pareada.py com outras unidades de reamostragem: patch e blocos de 25 km sorteados dentro
de cada fold (protocolo anterior), células de 10, 25 (principal) e 40 km sorteadas dentro de cada área, e células
de 25 km sem estratificação. Para cada variante, registra os limites do IC95% dos ganhos dos refinadores
principais em relação à máscara inicial.

Saída: tabelas/parcelas/sensibilidade_blocos.csv
Uso: python3 -I scripts/parcelas/sensibilidade_blocos.py [--reamostras 10000]
"""
import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
import estatistica_pareada as ep  # noqa: E402

VARIANTS = [('patch_fold', 0, 'fold'), ('25_fold', 25, 'fold'), ('10_area', 10, 'area'),
            ('25_area', 25, 'area'), ('40_area', 40, 'area'), ('25_global', 25, 'global')]
METRICS = ['iou', 'boundary_iou', 'gtc', 'ap', 'ar']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reamostras', type=int, default=10000)
    parser.add_argument('--semente', type=int, default=20261125)
    a = parser.parse_args()
    rows = []
    for label, size, mode in VARIANTS:
        out = ep.run(SimpleNamespace(reamostras=a.reamostras, semente=a.semente, tamanho_bloco=size,
                                     modo=mode, sufixo='_sens'))
        for r in out:
            if r['family'] == 'principal' and r['method_b'] == 'coarse' and r['metric'] in METRICS:
                rows.append(dict(variante=label, producer=r['producer'], method=r['method_a'], metric=r['metric'],
                                 gain_mean=r['gain_mean'], ci95_low=r['ci95_low'], ci95_high=r['ci95_high'],
                                 blocks=r['blocks']))
    for stale in ('comparacoes_sens.csv', 'transferencia_contraste_sens.csv', 'estatistica_sens.json'):
        (ep.TABLES / stale).unlink(missing_ok=True)
    with (ep.TABLES / 'sensibilidade_blocos.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(len(rows), 'linhas')


if __name__ == '__main__':
    main()
