#!/usr/bin/env python3
"""Tabelas dos Apêndices A (resultados por fold), B (AP50/AR50 por faixa de área) e C (sensibilidade
dos intervalos à unidade de reamostragem).

Entradas: tabelas/parcelas/metricas_por_fold.csv (estatistica_pareada.py) e sensibilidade_blocos.csv
          (sensibilidade_blocos.py).
Saída:    tabelas/parcelas/resultados_por_fold.tex, ganhos_por_fold.tex, ap_ar_faixas.tex
          e sensibilidade_blocos.tex.

O SegRefiner entra automaticamente quando os cinco folds estiverem consolidados.
A coluna `fold` do CSV é a partição de teste; as tabelas usam o fold experimental.
Uso: python3 scripts/parcelas/apendices.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

TAB = Path(__file__).resolve().parents[2] / 'tabelas' / 'parcelas'
EXP_OF_TEST = {5: 1, 1: 2, 2: 3, 3: 4, 4: 5}  # partição de teste -> fold experimental
TEST_OF_EXP = {fold: test for test, fold in EXP_OF_TEST.items()}
PRODUCERS = [('hrnet', 'HRNet'), ('unet2d', 'U-Net 2D'), ('sintetica', 'máscaras sintéticas'),
             ('neurofuser_cnn', 'NeuroFuser CNN')]
METHODS = [('coarse', 'Inicial'), ('cascadepsp', 'CascadePSP'), ('segrefiner', 'SegRefiner'),
           ('samrefiner_pp_hf', 'SAMR.++ HF-B')]
FOLD_COLS = [('iou', 'IoU'), ('boundary_iou', 'BIoU'), ('gtc', 'GTC'), ('ap', 'AP$_{50}$'), ('ar', 'AR$_{50}$'),
             ('precision', 'Prec.'), ('recall', 'Rec.')]
SENS_LABELS = {'patch_fold': 'Patch, por fold', '25_fold': 'Bloco de 25 km, por fold',
               '10_area': 'Célula de 10 km, por área', '25_area': 'Célula de 25 km, por área$^{*}$',
               '40_area': 'Célula de 40 km, por área', '25_global': 'Célula de 25 km, sem estratos'}
SENS_METHODS = {'cascadepsp': 'CascadePSP', 'segrefiner': 'SegRefiner', 'samrefiner_pp_hf': 'SAMR.++ HF-B'}
SIZE_COLS = [('ap_small', 'AP$_{50}$'), ('ar_small', 'AR$_{50}$'), ('ap_medium', 'AP$_{50}$'), ('ar_medium', 'AR$_{50}$')]


def fmt(v, signed=False, digits=2):
    v = round(100 * v, digits) + 0.0  # evita "-0,00"
    s = f'{v:+.{digits}f}' if signed else f'{v:.{digits}f}'
    return s.replace('.', '{,}').replace('-', '$-$')


def load():
    data = defaultdict(dict)
    for row in csv.DictReader((TAB / 'metricas_por_fold.csv').open()):
        data[(row['method'], row['producer'])][EXP_OF_TEST[int(row['fold'])]] = row
    producers = [(p, lab) for p, lab in PRODUCERS if len(data[('coarse', p)]) == 5]
    methods = [(m, lab) for m, lab in METHODS if all(len(data[(m, p)]) == 5 for p, _ in producers)]
    return data, methods, producers


def hf_abbr(method_keys):
    return r' SAMR.++: SAMRefiner++. HF-B: HyperFree Base.' if 'samrefiner_pp_hf' in method_keys else ''


def fold_gain(data, method, producer, fold, metric):
    initial = float(data[('coarse', producer)][fold][metric])
    refined = float(data[(method, producer)][fold][metric])
    return initial - refined if metric == 'gtc' else refined - initial


def fold_tables(data, methods, producers):
    abbr = hf_abbr([m for m, _ in methods])
    out = ['% Gerado por scripts/parcelas/apendices.py; não editar à mão.']
    for p, plab in producers:
        out += [r'\begin{table}[htbp]', r'\centering', r'\footnotesize',
                rf'\caption{{Métricas por fold experimental sobre as máscaras iniciais de {plab}.}}',
                rf'\label{{tab:folds_{p}}}', r'\begin{tabular}{@{}llrrrrrrr@{}}', r'\toprule',
                'Configuração & Fold & ' + ' & '.join(h for _, h in FOLD_COLS) + r' \\', r'\midrule']
        for i, (m, mlab) in enumerate(methods):
            if i:
                out.append(r'\addlinespace')
            for f in range(1, 6):
                row = data[(m, p)][f]
                out.append((mlab if f == 1 else '') + f' & {f} & '
                           + ' & '.join(fmt(float(row[k])) for k, _ in FOLD_COLS) + r' \\')
            values = [[float(data[(m, p)][f][k]) for f in range(1, 6)] for k, _ in FOLD_COLS]
            out.append(r' & Média & ' + ' & '.join(fmt(np.mean(v)) for v in values) + r' \\')
            out.append(r' & DP & ' + ' & '.join(fmt(np.std(v, ddof=1)) for v in values) + r' \\')
        out += [r'\bottomrule', r'\end{tabular}',
                r'\legend{Fonte: elaborado pelo autor. Valores em escala 0--100; GTC menor indica melhora. '
                r'Fold experimental 1 testa a partição 5, e os demais seguem a Tabela~\ref{tab:folds}. '
                r'Média não ponderada e desvio padrão amostral entre os folds.' + abbr + r'}',
                r'\end{table}', '']
    (TAB / 'resultados_por_fold.tex').write_text('\n'.join(out))


def gain_tables(data, methods, producers):
    out = ['% Gerado por scripts/parcelas/apendices.py; não editar à mão.']
    for method, method_label in methods:
        if method == 'coarse':
            continue
        label = 'tab:ganhos_por_fold' if method == 'cascadepsp' else f'tab:ganhos_por_fold_{method}'
        out += [r'\begin{table}[!htbp]', r'\centering', r'\footnotesize',
                rf'\caption{{Ganhos do {method_label} por fold experimental em relação às máscaras iniciais.}}',
                rf'\label{{{label}}}', r'\setlength{\tabcolsep}{4pt}',
                r'\begin{tabular}{@{}lccrrrrrrr@{}}', r'\toprule',
                'Origem & Fold & Teste & ' + ' & '.join(h for _, h in FOLD_COLS) + r' \\', r'\midrule']
        for i, (producer, producer_label) in enumerate(producers):
            if i:
                out.append(r'\addlinespace')
            for fold, test in sorted(TEST_OF_EXP.items()):
                gains = [fmt(fold_gain(data, method, producer, fold, k), signed=True) for k, _ in FOLD_COLS]
                cells = [producer_label if fold == 1 else '', str(fold), str(test), *gains]
                out.append(' & '.join(cells) + r' \\')
        out += [r'\bottomrule', r'\end{tabular}',
                r'\legend{Fonte: elaborado pelo autor. Teste identifica a partição do PASTIS. '
                r'Os valores estão em pontos percentuais. Na GTC, o ganho é a redução do erro. '
                r'Valores positivos indicam melhora em todas as métricas.' + hf_abbr([method]) + r'}',
                r'\end{table}', '']
    (TAB / 'ganhos_por_fold.tex').write_text('\n'.join(out))


def size_table(data, methods, producers):
    out = ['% Gerado por scripts/parcelas/apendices.py; não editar à mão.',
           r'\begin{table}[htbp]', r'\centering', r'\small',
           r'\caption{AP$_{50}$ e AR$_{50}$ por faixa de área, com média entre os cinco folds.}',
           r'\label{tab:ap_ar_faixas}', r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
           r' & \multicolumn{2}{c}{Pequenos (1--1.024 px)} & \multicolumn{2}{c}{Médios (1.025--9.216 px)} \\',
           r'\cmidrule(lr){2-3}\cmidrule(l){4-5}',
           'Configuração & ' + ' & '.join(h for _, h in SIZE_COLS) + r' \\', r'\midrule']
    for i, (p, plab) in enumerate(producers):
        if i:
            out.append(r'\midrule')
        out.append(rf'\multicolumn{{5}}{{@{{}}l}}{{\textit{{{plab}}}}} \\')
        base = {k: np.mean([float(data[('coarse', p)][f][k]) for f in range(1, 6)]) for k, _ in SIZE_COLS}
        for m, mlab in methods:
            vals = {k: np.mean([float(data[(m, p)][f][k]) for f in range(1, 6)]) for k, _ in SIZE_COLS}
            cells = [fmt(vals[k]) if m == 'coarse' else f'{fmt(vals[k])} ({fmt(vals[k] - base[k], True)})'
                     for k, _ in SIZE_COLS]
            out.append(f'{mlab} & ' + ' & '.join(cells) + r' \\')
    out += [r'\bottomrule', r'\end{tabular}',
            r'\legend{Fonte: elaborado pelo autor. Valores em escala 0--100; entre parênteses, diferença pareada '
            r'em relação à máscara inicial da mesma origem, em p.p.}', r'\end{table}', '']
    (TAB / 'ap_ar_faixas.tex').write_text('\n'.join(out))


def sensitivity_table():
    rows = list(csv.DictReader((TAB / 'sensibilidade_blocos.csv').open()))
    variants = list(dict.fromkeys(r['variante'] for r in rows))
    patch = {(r['producer'], r['method'], r['metric']): float(r['ci95_high']) - float(r['ci95_low'])
             for r in rows if r['variante'] == 'patch_fold'}
    example = [p for p, _ in PRODUCERS if any(r['producer'] == p for r in rows)]
    methods = [m for m in SENS_METHODS if any(r['method'] == m for r in rows)]
    plab = dict(PRODUCERS)
    out = ['% Gerado por scripts/parcelas/apendices.py; não editar à mão.',
           r'\begin{table}[htbp]', r'\centering', r'\footnotesize',
           r'\caption{Sensibilidade dos intervalos bootstrap à unidade de reamostragem.}',
           r'\label{tab:sensibilidade_blocos}', r'\setlength{\tabcolsep}{1.5pt}',
           r'\begin{tabular}{@{}lrrr' + 'r' * len(example) + '@{}}', r'\toprule',
           r' & & & & \multicolumn{' + str(len(example)) + r'}{c}{IC95\% do ganho de IoU} \\',
           r'\cmidrule(l){5-' + str(4 + len(example)) + '}',
           r'Unidade & Unidades & Largura & Razão & ' + ' & '.join(plab[p] for p in example) + r' \\',
           r'\midrule']
    for method in methods:
        out.append(rf'\multicolumn{{{4 + len(example)}}}{{@{{}}l}}{{\textit{{{SENS_METHODS[method]}}}}} \\')
        for variant in variants:
            sub = [r for r in rows if r['variante'] == variant and r['method'] == method]
            widths = [float(r['ci95_high']) - float(r['ci95_low']) for r in sub]
            ratio = np.mean([w / patch[(r['producer'], method, r['metric'])] for w, r in zip(widths, sub)])
            nb = np.mean([float(r['blocks']) for r in sub])
            cells = []
            for p in example:
                row = next(r for r in sub if r['producer'] == p and r['metric'] == 'iou')
                lo, hi = (float(row[field]) for field in ('ci95_low', 'ci95_high'))
                digits = 3 if any(0 < abs(value) < 0.00005 for value in (lo, hi)) else 2
                cells.append(f'[{fmt(lo, digits=digits)}; {fmt(hi, digits=digits)}]')
            out.append(f'{SENS_LABELS[variant]} & {nb:.0f} & {fmt(np.mean(widths))} & '
                       + f'{ratio:.2f}'.replace('.', '{,}') + ' & ' + ' & '.join(cells) + r' \\')
        out.append(r'\addlinespace')
    out += [r'\bottomrule', r'\end{tabular}',
            r'\legend{Fonte: elaborado pelo autor. Largura: média, em p.p., da largura do IC95\% dos ganhos de cada '
            r'refinador em relação à máscara inicial, nas cinco métricas principais e nas origens avaliadas. $^{*}$Unidade da análise principal. '
            r'Unidades: total de unidades sorteáveis. Razão: largura relativa à reamostragem por patch dentro do fold, '
            r'média dos contrastes. Por fold: blocos formados pelos patches de uma partição em uma célula, sorteados '
            r'dentro de cada fold. Por área e sem estratos: células com os patches de todas as partições, sorteadas '
            r'dentro de cada área ou entre todas as células.' + hf_abbr(methods) + r'}', r'\end{table}', '']
    (TAB / 'sensibilidade_blocos.tex').write_text('\n'.join(out))


if __name__ == '__main__':
    data, methods, producers = load()
    fold_tables(data, methods, producers)
    gain_tables(data, methods, producers)
    size_table(data, methods, producers)
    sensitivity_table()
    print('Configurações incluídas:', ', '.join(lab for _, lab in methods))
