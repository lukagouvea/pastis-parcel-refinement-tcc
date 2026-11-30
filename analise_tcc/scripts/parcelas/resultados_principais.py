#!/usr/bin/env python3
"""Tabelas das Seções 4.1 (fontes conhecidas) e 4.2 (transferência para a NeuroFuser CNN).

Entrada:  tabelas/parcelas/comparacoes.csv (estatistica_pareada.py).
Saídas:   tabelas/parcelas/principal.tex          (HRNet e U-Net 2D, label tab:principal)
          tabelas/parcelas/transferencia.tex      (NeuroFuser CNN, label tab:transferencia)
          tabelas/parcelas/ablacao_samrefiner.tex (contrastes da cabeça de IoU do HyperFree)

Cada bloco traz a máscara inicial (média e DP entre folds) e, para cada refinador, o ganho médio em p.p.
(positivo = melhora; na GTC, redução do erro), o número de folds com ganho positivo e, na linha de baixo,
o IC95% do bootstrap pareado por blocos espaciais nas cinco métricas principais. Precision e Recall são
auxiliares e aparecem sem IC. Refinadores e origens entram automaticamente quando estiverem em
comparacoes.csv com os cinco folds.
Uso: python3 -I scripts/parcelas/resultados_principais.py
"""
import csv
from pathlib import Path

TAB = Path(__file__).resolve().parents[2] / 'tabelas' / 'parcelas'
PRODUCERS = {'hrnet': 'HRNet', 'unet2d': 'U-Net 2D', 'neurofuser_cnn': 'NeuroFuser CNN'}
KNOWN = ['hrnet', 'unet2d']
REFINERS = [('cascadepsp', 'CascadePSP'), ('segrefiner', 'SegRefiner'), ('samrefiner_pp_hf', 'SAMRefiner++ HyperFree-B')]
SHORT = {'cascadepsp': 'CascadePSP', 'segrefiner': 'SegRefiner', 'samrefiner_pp_hf': 'SAMR.++ HF-B'}
MAIN_METRICS = [('iou', 'IoU'), ('boundary_iou', 'BIoU'), ('gtc', 'GTC'), ('ap', 'AP$_{50}$'), ('ar', 'AR$_{50}$')]
AUX_METRICS = [('precision', 'Prec.'), ('recall', 'Rec.')]
METRICS = MAIN_METRICS + AUX_METRICS
NCOL = len(METRICS) + 1


def num(v, signed=False, digits=2):
    v = round(100 * v, digits) + 0.0
    s = f'{v:+.{digits}f}' if signed else f'{v:.{digits}f}'
    return s.replace('.', '{,}').replace('-', '$-$')


def ci(lo, hi):
    digits = 3 if any(0 < abs(value) < 0.00005 for value in (lo, hi)) else 2
    return r'{\fontsize{6}{7}\selectfont[' + num(lo, digits=digits) + '; ' + num(hi, digits=digits) + ']}'


def header(caption, label, first):
    return ['% Gerado por scripts/parcelas/resultados_principais.py; não editar à mão.',
            r'\begin{table}[htbp]', r'\centering', r'\scriptsize', rf'\caption{{{caption}}}', rf'\label{{{label}}}',
            r'\setlength{\tabcolsep}{1.7pt}', r'\begin{tabular}{@{}l' + 'r' * len(MAIN_METRICS) + r'@{\hspace{7pt}}'
            + 'r' * len(AUX_METRICS) + '@{}}', r'\toprule',
            rf' & \multicolumn{{{len(MAIN_METRICS)}}}{{c}}{{Principais}} & \multicolumn{{{len(AUX_METRICS)}}}{{c}}{{Auxiliares}} \\',
            rf'\cmidrule(lr){{2-{len(MAIN_METRICS) + 1}}}\cmidrule(l){{{len(MAIN_METRICS) + 2}-{NCOL}}}',
            f'{first} & ' + ' & '.join(h for _, h in METRICS) + r' \\', r'\midrule']


def gain_rows(label, rows):
    """Duas linhas: ganho (folds positivos) e IC nas métricas principais."""
    top = [f"{num(float(r['gain_mean']), True)}\\,({r['folds_positive']})" for r in rows]
    bottom = [ci(float(r['ci95_low']), float(r['ci95_high'])) for r in rows[:len(MAIN_METRICS)]]
    return [f'{label} & ' + ' & '.join(top) + r' \\',
            ' & ' + ' & '.join(bottom + [''] * len(AUX_METRICS)) + r' \\[1pt]']


def load():
    with (TAB / 'comparacoes.csv').open(newline='') as source:
        return {(r['producer'], r['method_a'], r['method_b'], r['metric']): r for r in csv.DictReader(source)}


def refiners_for(comp, producers):
    return [(m, lab) for m, lab in REFINERS if all((p, m, 'coarse', 'iou') in comp for p in producers)]


def hf_abbr(methods):
    return r' SAMR.++: SAMRefiner++. HF-B: HyperFree Base.' if 'samrefiner_pp_hf' in methods else ''


def block_table(comp, producers, label, caption, note):
    refiners = refiners_for(comp, producers)
    out = header(caption, label, 'Configuração')
    for i, p in enumerate(producers):
        if i:
            out.append(r'\midrule')
        if len(producers) > 1:
            out.append(rf'\multicolumn{{{NCOL}}}{{@{{}}l}}{{\textit{{{PRODUCERS[p]}}}}} \\')
        base = [comp[(p, refiners[0][0], 'coarse', k)] for k, _ in METRICS]
        out.append('Inicial & ' + ' & '.join(num(float(r['b_mean'])) for r in base) + r' \\')
        out.append(r'\quad DP & ' + ' & '.join(num(float(r['b_std'])) for r in base) + r' \\')
        for m, lab in refiners:
            out += gain_rows(f'$G$ {SHORT[m]}', [comp[(p, m, 'coarse', k)] for k, _ in METRICS])
    full_note = note + hf_abbr([m for m, _ in refiners])
    out += [r'\bottomrule', r'\end{tabular}', rf'\legend{{Fonte: elaborado pelo autor. {full_note}}}', r'\end{table}', '']
    return '\n'.join(out)


def hyperfree_ablation(comp):
    origins = ('hrnet', 'unet2d', 'neurofuser_cnn')
    contrasts = [
        ('samrefiner_pp_hf', 'samrefiner_hf_base', r'Base LoRA $-$ Base congelado'),
        ('samrefiner_pp_hf_gt', 'samrefiner_hf', r'Huge LoRA $-$ Huge congelado'),
        ('samrefiner_pp_hf', 'samrefiner_pp_hf_gt', r'Base LoRA $-$ Huge LoRA'),
    ]
    if not all((p, a, b, k) in comp for p in origins for a, b, _ in contrasts for k, _ in METRICS):
        return None
    out = header('Contrastes da adaptação por LoRA no HyperFree Base e Huge.', 'tab:ablacao_samrefiner', 'Contraste')
    for i, producer in enumerate(origins):
        if i:
            out.append(r'\midrule')
        out.append(rf'\multicolumn{{{NCOL}}}{{@{{}}l}}{{\textit{{{PRODUCERS[producer]}}}}} \\')
        for a, b, label in contrasts:
            out += gain_rows(label, [comp[(producer, a, b, k)] for k, _ in METRICS])
    out += [r'\bottomrule', r'\end{tabular}',
            r'\legend{Fonte: elaborado pelo autor. Base e Huge com LoRA usam a IoU com a referência para ordenar '
            r'os candidatos no treino. Diferenças médias em p.p. nos cinco folds. '
            r'Valores positivos favorecem a primeira variante do contraste, considerando a redução do erro na GTC. '
            r'Entre parênteses, número de folds com diferença positiva. A linha inferior apresenta o IC95\% '
            r'do bootstrap pareado por células de 25 km para as métricas principais.}',
            r'\end{table}', '']
    return '\n'.join(out)


NOTE = (r'Linhas Inicial e DP: média e desvio padrão entre os cinco folds, em escala 0--100 (na GTC, menor é '
        r'melhor). BIoU indica a Boundary IoU com faixa de até dois pixels de cada lado do contorno. '
        r'Linhas $G$: ganho médio em relação à máscara inicial, em p.p., positivo quando há melhora; na '
        r'GTC, o ganho é a redução do erro. Entre parênteses, número de folds com ganho positivo; abaixo, IC95\% '
        r'do bootstrap pareado por blocos espaciais (células de 25 km), estratificado por área, nas métricas principais.')
if __name__ == '__main__':
    comp = load()
    known = [p for p in KNOWN if (p, 'cascadepsp', 'coarse', 'iou') in comp]
    (TAB / 'principal.tex').write_text(block_table(
        comp, known, 'tab:principal',
        'Máscaras iniciais e ganhos dos refinadores sobre as origens usadas no ajuste.', NOTE))
    (TAB / 'transferencia.tex').write_text(block_table(
        comp, ['neurofuser_cnn'], 'tab:transferencia',
        'Máscaras iniciais e ganhos dos refinadores sobre a NeuroFuser CNN.', NOTE))
    ablation = hyperfree_ablation(comp)
    if ablation is not None:
        (TAB / 'ablacao_samrefiner.tex').write_text(ablation)
    print('Origens conhecidas:', known, '| refinadores:', [lab for _, lab in refiners_for(comp, known)])
