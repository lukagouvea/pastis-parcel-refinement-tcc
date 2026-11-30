#!/usr/bin/env python3
"""Ilustra AP e AR com as convenções vetoriais das demais métricas.

Exemplo sintético, sem resultados do PASTIS. Use --check-source para conferir
os valores executando compute_ap_ar_fast.py (requer PyTorch e scikit-image).
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle
from scipy import ndimage

from gerar_metricas import Diagram, FIGURES, INK, MUTED, PREDICTION, REFERENCE, REGIONS, ROOT, RULE


THRESHOLDS = (0.5, 0.75, 0.9)


def example():
    truth = np.zeros((11, 19), dtype=bool)
    prediction = np.zeros_like(truth)
    out = np.zeros(truth.shape, dtype=float)
    for rows, cols in [(slice(1, 4), slice(1, 5)),
                       (slice(1, 5), slice(9, 13)),
                       (slice(6, 10), slice(1, 5)),
                       (slice(6, 10), slice(9, 13))]:
        truth[rows, cols] = True
    # A numeração P segue a ordem dos escores, não a rotulação espacial.
    for rows, cols, score in [(slice(1, 4), slice(1, 5), 0.95),
                              (slice(1, 4), slice(15, 18), 0.90),
                              (slice(1, 4), slice(9, 13), 0.80),
                              (slice(7, 10), slice(2, 5), 0.70)]:
        prediction[rows, cols] = True
        out[rows, cols] = score
    return out, prediction, truth


def calculate():
    """Obtém as contagens e a curva diretamente das máscaras desenhadas."""
    out, prediction, truth = example()
    labels, count = ndimage.label(prediction, structure=np.ones((3, 3)))
    refs, n_gt = ndimage.label(truth, structure=np.ones((3, 3)))
    epsilon = 1e-8
    components = []
    for i in range(1, count + 1):
        region = labels == i
        score = out[region].sum() / (region.sum() + epsilon)
        ious = []
        for j in range(1, n_gt + 1):
            target = refs == j
            ious.append((region & target).sum() / ((region | target).sum() + epsilon))
        components.append((score, np.asarray(ious)))
    components.sort(key=lambda item: item[0], reverse=True)
    scores = np.array([item[0] for item in components])
    ious = np.array([item[1] for item in components])
    results = []
    for threshold in THRESHOLDS:
        used = set()
        tp = []
        for overlaps in ious:
            candidates = [j for j in range(n_gt) if j not in used and overlaps[j] > threshold]
            best = max(candidates, key=lambda j: overlaps[j]) if candidates else None
            tp.append(best is not None)
            if best is not None:
                used.add(best)
        tp = np.asarray(tp, dtype=bool)
        recall = np.cumsum(tp) / (n_gt + epsilon)
        precision = np.cumsum(tp) / (np.arange(1, count + 1) + epsilon)
        r = np.r_[0.0, recall, 1.0]
        p = np.r_[0.0, precision, 0.0]
        envelope = np.maximum.accumulate(p[::-1])[::-1]
        ap = np.sum(np.diff(r) * envelope[1:])
        results.append(dict(tp=tp, recall=recall, precision=precision,
                            r=r, envelope=envelope, ap=ap, ar=recall[-1]))
    assert n_gt == count == 4
    assert np.allclose(ious.max(axis=1), [1, 0, 0.75, 9 / 16])
    assert np.allclose([r['ap'] for r in results], [0.625, 0.25, 0.25])
    assert np.allclose([r['ar'] for r in results], [0.75, 0.25, 0.25])
    return scores, ious, results


def verify_source(results):
    source = ROOT / 'compute_ap_ar_fast.py'
    spec = importlib.util.spec_from_file_location('tcc_ap_ar_source', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out, prediction, truth = example()
    aps, ars = module.compute_ap_ar(out, prediction, truth, iou_thresholds=list(THRESHOLDS))
    assert np.allclose([float(v) for v in aps], [r['ap'] for r in results])
    assert np.allclose(ars, [r['ar'] for r in results])
    # Sem predições ou sem referência, ambas as saídas são zero.
    empty = np.zeros_like(truth)
    for pred, gt in [(empty, truth), (prediction, empty), (empty, empty)]:
        ap, ar = module.compute_ap_ar(out, pred, gt)
        assert float(ap[0]) == ar[0] == 0
    # Um par com IoU exatamente 0,5 deve ser rejeitado no limiar padrão.
    gt = np.array([[1, 1]], dtype=bool)
    pred = np.array([[1, 0]], dtype=bool)
    ap, ar = module.compute_ap_ar(np.ones_like(gt, dtype=float), pred, gt)
    assert float(ap[0]) == ar[0] == 0
    print('Conferência com compute_ap_ar_fast.py: exemplo, vazios e limiar estrito corretos.')


def masks(diagram):
    _, prediction, truth = example()
    diagram.grid(prediction, truth, 40, 65, 22)
    for col, row, label in [(3, 2.5, r'$P_1,G_1$'), (16.5, 2.5, r'$P_2$'),
                            (11, 2.5, r'$P_3,G_2$'), (3.5, 8.5, r'$P_4,G_3$'),
                            (11, 8, r'$G_4$')]:
        diagram.text(40 + col * 22, 65 + row * 22, label, size=13, align='center')


def ap_diagram(results):
    d = Diagram('ap', 'AP por componentes conexos', 790,
                'Exemplo sintético de AP: quatro predições ordenadas por escore e quatro '
                'componentes de referência. Com IoU maior que 0,5, a sequência é TP, FP, TP, TP. '
                'A área sob a envoltória de precisão é 0,625 e a revocação final é 0,75.')
    d.text(250, 28, '(a) Máscaras e componentes', size=19, align='center')
    masks(d)
    d.text(850, 28, r'(b) Ordem de escore; $\tau=0{,}5$', size=19, align='center')
    xs = (530, 615, 755, 900, 1000, 1120)
    headers = (r'$k$', r'$s_k$', 'Associação', 'Tipo', r'$p_k$', r'$r_k$')
    for x, value in zip(xs, headers):
        d.text(x, 80, value, size=17, align='center')
    d.line(500, 105, 1170, 105)
    rows = [('$1$', '$0{,}95$', r'$P_1\leftrightarrow G_1$', 'TP', '$1$', '$1/4$'),
            ('$2$', '$0{,}90$', r'$P_2$: sem par', 'FP', '$1/2$', '$1/4$'),
            ('$3$', '$0{,}80$', r'$P_3\leftrightarrow G_2$', 'TP', '$2/3$', '$2/4$'),
            ('$4$', '$0{,}70$', r'$P_4\leftrightarrow G_3$', 'TP', '$3/4$', '$3/4$')]
    for i, row in enumerate(rows):
        for x, value in zip(xs, row):
            d.text(x, 135 + i * 48, value, size=16, align='center')
    d.mask_legend(345)
    d.line(40, 382, 1160, 382)
    d.text(600, 414, '(c) Precisão e revocação por componentes', size=19, align='center')
    ax = d.figure.add_axes([0.10, 0.13, 0.39, 0.285])
    result = results[0]
    r, p = result['r'], result['envelope']
    ax.fill_between(r, 0, p, step='pre', color=REGIONS['tp'][0], alpha=0.85)
    ax.step(r, p, where='pre', color=REGIONS['tp'][1], linewidth=1.8)
    ax.plot(result['recall'], result['precision'], 'o--', color=PREDICTION,
            linewidth=1.2, markersize=5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.06)
    ax.set_xticks([0, .25, .5, .75, 1], ['$0$', '$1/4$', '$1/2$', '$3/4$', '$1$'])
    ax.set_yticks([0, .5, .75, 1], ['$0$', '$1/2$', '$3/4$', '$1$'])
    ax.set_xlabel(r'Revocação $r_k$', fontsize=16)
    ax.set_ylabel(r'Precisão $p_k$', fontsize=16)
    ax.tick_params(labelsize=14)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.spines['left'].set_color(INK)
    ax.spines['bottom'].set_color(INK)
    ax.grid(color=RULE, linewidth=.5, alpha=.6)
    d.line(680, 478, 722, 478, color=PREDICTION, style='dashed', width=1.3)
    d.text(736, 478, 'Pontos acumulados', size=17)
    d.line(680, 520, 722, 520, color=REGIONS['tp'][1], width=2)
    d.text(736, 520, 'Envoltória de precisão', size=17)
    d.text(900, 601, r'$\mathrm{AP}_{\tau}=\sum_k(r_k-r_{k-1})\,\widehat p_k$',
           size=22, align='center', max_width=490)
    d.text(900, 674, r'$\mathrm{AP}_{0{,}5}=\frac14+\frac14\cdot\frac34+\frac14\cdot\frac34=0{,}625$',
           size=22, align='center', max_width=520)
    return d


def ar_diagram(ious):
    d = Diagram('ar', 'AR por componentes e limiar de IoU', 610,
                'As mesmas máscaras da figura AP ilustram a recuperação de componentes '
                'nos limiares 0,5, 0,75 e 0,9, com comparação estrita. As revocações finais '
                'são 3/4, 1/4 e 1/4. Cada coluna representa a revocação no limiar correspondente.')
    d.text(250, 28, '(a) Máscaras e componentes', size=19, align='center')
    masks(d)
    d.text(850, 28, r'(b) Associação com $\mathrm{IoU}>\tau$', size=19, align='center')
    for x, label in [(550, 'Referência'), (720, r'$\tau=0{,}5$'),
                     (895, r'$\tau=0{,}75$'), (1070, r'$\tau=0{,}9$')]:
        d.text(x, 80, label, size=17, align='center')
    d.line(490, 105, 1160, 105)
    for j in range(4):
        y = 135 + j * 46
        d.text(550, y, f'$G_{j+1}$', size=18, align='center')
        for x, threshold in zip((720, 895, 1070), THRESHOLDS):
            matched = np.flatnonzero(ious[:, j] > threshold)
            fill, stroke, hatch = REGIONS['tp' if len(matched) else 'fn']
            d.axes.add_patch(Rectangle((x - 65, y - 18), 130, 36,
                                      facecolor=fill, edgecolor=stroke,
                                      linewidth=.5, hatch=hatch))
            value = f'$P_{matched[0]+1}$' if len(matched) else 'Sem par'
            d.text(x, y, value, size=16, align='center')
    d.mask_legend(345)
    d.line(40, 382, 1160, 382)
    d.text(215, 433, r'$N_G=4$', size=24, align='center')
    for x, value in zip((720, 895, 1070), ('$3/4$', '$1/4$', '$1/4$')):
        d.text(x, 433, value, size=24, align='center')
    d.text(520, 433, r'$\mathrm{AR}_{\tau}$:', size=23, align='center')
    d.text(600, 516, r'$\mathrm{AR}_{\tau}=\frac{TP_{\mathrm{obj}}}{N_G+\varepsilon}$',
           size=27, align='center')
    d.text(600, 579, 'Cada componente de referência conta uma vez em cada limiar.',
           size=17, color=MUTED, align='center')
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=FIGURES)
    parser.add_argument('--preview-dir', type=Path)
    parser.add_argument('--check-source', action='store_true')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
    _, ious, results = calculate()
    if args.check_source:
        verify_source(results)
    for diagram in (ap_diagram(results), ar_diagram(ious)):
        diagram.save(args.output_dir, args.preview_dir)
        # Corrige a proveniência herdada do exportador das figuras anteriores.
        svg = args.output_dir / (diagram.name + '.svg')
        content = svg.read_text()
        content = content.replace('gerar_metricas.py', 'gerar_ap_ar.py').replace('2026-10-13', '2026-10-22')
        svg.write_text(content)
        print(f'Gerados: {diagram.name}.svg e {diagram.name}.pdf')
    print('AP: 0,625; 0,25; 0,25. AR: 0,75; 0,25; 0,25 (limiares 0,5; 0,75; 0,9).')


if __name__ == '__main__':
    main()
