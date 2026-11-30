#!/usr/bin/env python3
"""Mapa vetorial da revisão, com a tipografia e a paleta das figuras do TCC."""
import argparse
import csv
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from fontes_figuras import configurar_fontes
from renderizar_svg import svg_to_pdf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figuras/revisao'
INK, MUTED, EDGE = '#26323B', '#66737D', '#C7CED3'
FACE = '#F1F3F4'
# Mesma largura física dos diagramas complementares: 6,30 polegadas.
WIDTH, HEIGHT = 453.6, 470.0
CATEGORIES = {'produtores', 'integrados', 'delimitacao_parcelas', 'posteriores', 'escores',
              'modelos', 'prompts'}


def read_articles():
    with (OUT / 'artigos.csv').open(encoding='utf-8', newline='') as stream:
        articles = list(csv.DictReader(stream))
    keys = [row['chave'] for row in articles]
    if len(keys) != len(set(keys)):
        raise ValueError('Há chaves repetidas em artigos.csv.')
    bib = (ROOT / 'referencias.bib').read_text(encoding='utf-8')
    tex = (ROOT / 'UFV-modelo-TCC.tex').read_text(encoding='utf-8')
    chapter = tex.split(r'\chapter{Revisão bibliográfica}', 1)[1].split(r'\chapter{Metodologia}', 1)[0]
    cited = {key.strip() for group in re.findall(r'\\cite\w*\{([^}]+)\}', chapter) for key in group.split(',')}
    for row in articles:
        if not re.search(r'@\w+\s*\{\s*' + re.escape(row['chave']) + r'\s*,', bib):
            raise ValueError(f"Artigo ausente do BibTeX: {row['chave']}")
        if row['chave'] not in cited:
            raise ValueError(f"Artigo não citado na revisão: {row['chave']}")
        if row['categoria'] not in CATEGORIES:
            raise ValueError(f"Categoria desconhecida: {row['categoria']}")
        int(row['ano'])
    evaluated = {row['chave'] for row in articles if row['papel'] == 'refinador_avaliado'}
    if evaluated != {'cascadepsp', 'segrefiner', 'samrefiner'}:
        raise ValueError('Os marcadores devem identificar as bases dos três refinadores do estudo.')
    return articles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview-dir', type=Path, help='Pasta opcional para uma prévia PNG do PDF final.')
    args = parser.parse_args()
    articles = read_articles()
    configurar_fontes()
    plt.rcParams.update({
        'font.size': 8, 'text.color': INK,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
        'svg.hashsalt': 'tcc-mapa-revisao-20261014',
    })
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis('off')
    by_key = {row['chave']: row for row in articles}
    placed = set()
    text_regions = []
    article_labels = []

    def label(x, y, text, *, size=7.8, weight='normal', color=INK, ha='center', region=None):
        artist = ax.text(x, y, text, ha=ha, va='center', fontsize=size,
                         weight=weight, color=color, linespacing=1.2, zorder=5)
        if region:
            text_regions.append((artist, region))
        return artist

    def panel(x, y, width, height, title, *, context=False):
        ax.add_patch(Rectangle((x, y), width, height, facecolor='white',
                               edgecolor=EDGE, lw=.75,
                               linestyle=(0, (3, 2)) if context else 'solid', zorder=3))
        ax.add_patch(Rectangle((x + .4, y + .4), width - .8, 24,
                               facecolor=FACE, edgecolor='none', zorder=3))
        label(x + width / 2, y + 12, title, size=8.2,
              region=(x + 3, y + 1, x + width - 3, y + 24))
        return (x + 5, y + 25, x + width - 5, y + height - 3)

    def article(key, x, y, region, *, size=7.8):
        row = by_key[key]
        if key in placed:
            raise ValueError(f'Artigo representado duas vezes: {key}')
        placed.add(key)
        evaluated = row['papel'] == 'refinador_avaliado'
        if evaluated:
            ax.add_patch(Circle((x - 5, y), radius=1.7, facecolor=INK, edgecolor='none', zorder=5))
        artist = label(x, y, f"{row['nome']} ({row['ano']})", ha='left', size=size,
                       weight='bold' if evaluated else 'normal', region=region)
        article_labels.append((key, artist, evaluated))

    def path(points, *, context=False, arrow=True):
        style = (0, (3, 2)) if context else 'solid'
        for start, end in zip(points[:-2], points[1:-1]):
            ax.plot([start[0], end[0]], [start[1], end[1]], color=MUTED,
                    lw=.8, linestyle=style, zorder=1)
        if arrow:
            ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle='-|>',
                                         mutation_scale=8, color=MUTED, lw=.8,
                                         linestyle=style, shrinkA=0, shrinkB=0, zorder=1))
        else:
            start, end = points[-2:]
            ax.plot([start[0], end[0]], [start[1], end[1]], color=MUTED,
                    lw=.8, linestyle=style, zorder=1)

    # Os nós superiores se relacionam com a produção ou o suporte ao refinamento.
    reg = panel(7, 13, 147, 95, 'Refinamento integrado\n(específico do modelo)', context=True)
    for key, y in zip(('pointrend', 'bmask_rcnn', 'refinemask', 'mask_transfiner'),
                      (48, 64, 80, 96)):
        article(key, 19, y, reg)
    reg = panel(169, 13, 138, 80, 'Produção da máscara inicial\n(bases dos produtores do TCC)')
    for key, y in zip(('unet', 'wang2021_hrnet', 'yuan2020_ocr'), (48, 64, 80)):
        article(key, 181, y, reg)
    path([(154, 64), (169, 64)], context=True, arrow=False)
    # Ambos os grupos incluem trabalhos agrícolas. A distinção explicita o papel
    # no TCC: bases dos produtores usados ou contexto de delimitação de parcelas.
    reg = panel(322, 13, 125, 95, 'Delimitação de parcelas\n(aprendizagem de fronteiras)', context=True)
    for key, y in zip(('resunet', 'gtc', 'seanet', 'tsanet'), (48, 64, 80, 96)):
        article(key, 334, y, reg)
    path([(307, 64), (322, 64)], context=True, arrow=False)
    reg = panel(322, 117, 125, 59, 'Modelos para prompts', context=True)
    for key, y in zip(('sam', 'hyperfree'), (152, 168)):
        article(key, 334, y, reg)

    # Entrada e ramificação: alternativas de intervenção sobre uma predição pronta.
    ax.add_patch(Rectangle((166, 127), 147, 35, facecolor='#E8EDF3',
                           edgecolor='#617B93', lw=.8, zorder=3))
    label(239.5, 138, 'Imagem + máscara inicial', size=8.2)
    label(239.5, 152, 'refinamento independente', size=7.0, color=MUTED)
    path([(238, 93), (238, 127)])
    label(244, 110, 'predição', size=7.0, color=MUTED, ha='left')
    label(305, 110, 'Imagem', size=7.6)
    path([(284, 110), (278, 110), (278, 127)])
    path([(239.5, 162), (239.5, 180)], arrow=False)
    ax.add_patch(Circle((239.5, 180), radius=1.5, facecolor=MUTED, edgecolor='none'))
    for x in (77, 227, 377):
        path([(239.5, 180), (x, 180), (x, 207)])

    reg = panel(7, 207, 140, 111, 'Redes neurais\nconvolucionais')
    for key, y in zip(('deepstrip', 'segfix', 'cascadepsp', 'bpr', 'crm'),
                      (242, 258, 274, 290, 306)):
        article(key, 21, y, reg)

    reg = panel(158, 207, 138, 111, 'Difusão e aprendizagem\ncontrastiva')
    for key, y, mechanism in (
        ('segrefiner', 242, 'difusão discreta'),
        ('idgbr', 270, 'difusão latente'),
        ('phoenix', 298, 'perturbação e contraste'),
    ):
        article(key, 172, y, reg)
        label(172, y + 11, mechanism, size=6.9, color=MUTED, ha='left', region=reg)

    reg = panel(307, 207, 140, 72, 'Prompts para modelos\nfundacionais')
    for key, y in (('samrefiner', 242), ('promptmoe', 260)):
        article(key, 321, y, reg)
    path([(384.5, 176), (384.5, 193), (422, 193), (422, 207)], context=True, arrow=False)
    reg = panel(322, 302, 125, 44, 'Estudo dos prompts', context=True)
    article('mastering_sam_prompts', 334, 336, reg)
    path([(384.5, 302), (384.5, 279)], context=True, arrow=False)

    # As famílias convergem para a saída; os caminhos não atravessam os nós de apoio.
    path([(77, 318), (77, 337), (227, 337)], arrow=False)
    path([(227, 318), (227, 337)], arrow=False)
    path([(313, 279), (303, 279), (303, 337), (227, 337)], arrow=False)
    ax.add_patch(Circle((227, 337), radius=1.5, facecolor=MUTED, edgecolor='none'))
    path([(227, 337), (227, 380)])
    ax.add_patch(Rectangle((157, 380), 144, 30, facecolor='#E2F0E9',
                           edgecolor='#347763', lw=.8, zorder=3))
    label(229, 395, 'Máscara refinada', size=8.5)

    # Quarto ramo externo: recebe escores do produtor, sem acessar suas camadas.
    # A conexão sai do produtor antes da máscara binária e contorna os demais nós.
    path([(169, 80), (161, 80), (161, 155), (3, 155), (3, 385), (7, 385)])
    label(15, 169, 'logits / probabilidades', size=7.0, color=MUTED, ha='left')
    reg = panel(7, 351, 140, 93, 'Escores contínuos\n(logits / probabilidades)')
    article('densecrf', 21, 385, reg)
    label(21, 396, 'probabilidades + imagem', size=6.9, color=MUTED, ha='left', region=reg)
    article('patchrefinenet', 21, 414, reg, size=7.5)
    label(21, 425, 'escores antes da binarização', size=6.9, color=MUTED, ha='left', region=reg)
    path([(147, 395), (157, 395)])

    # Legenda sem codificar treinamento ou desempenho pela cor.
    ax.add_patch(Circle((14, 452), radius=1.7, facecolor=INK, edgecolor='none'))
    label(21, 452, 'Base de refinador do estudo', size=7.4, ha='left')
    path([(184, 452), (204, 452)])
    label(211, 452, 'Fluxo de dados', size=7.4, ha='left')
    path([(304, 452), (324, 452)], context=True, arrow=False)
    label(331, 452, 'Relação bibliográfica', size=7.4, ha='left')

    if placed != set(by_key):
        raise ValueError(f'Artigos não representados: {set(by_key) - placed}')
    # Conferência de legibilidade: textos devem permanecer dentro de seus nós.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist, (left, upper, right, lower) in text_regions:
        bounds = artist.get_window_extent(renderer).transformed(ax.transData.inverted())
        if bounds.x0 < left or bounds.x1 > right or bounds.y0 < upper or bounds.y1 > lower:
            raise ValueError(f'Texto ultrapassa sua região: {artist.get_text()} / {bounds.bounds}')
    # O LaTeX incorpora a arte do PDF, mas não suas anotações de links. Por isso,
    # gera uma camada TikZ com links internos sobre os limites reais dos nomes.
    # Os destinos cite.<chave> são os produzidos por abntex2cite/hyperref.
    wrapper = [
        '% Gerado por scripts/gerar_mapa_revisao.py; não editar coordenadas à mão.',
        r'\begin{tikzpicture}',
        r'\node[anchor=south west,inner sep=0pt,outer sep=0pt] (maparevisao) at (0,0) {%',
        r'  \includegraphics[width=\textwidth]{figuras/revisao/mapa_revisao_bibliografica.pdf}};',
        r'\begin{scope}[x={(maparevisao.south east)},y={(maparevisao.north west)}]',
    ]
    for key, artist, evaluated in article_labels:
        bounds = artist.get_window_extent(renderer).transformed(ax.transData.inverted())
        left = max(0, min(bounds.x0, bounds.x1) - (8 if evaluated else 2))
        right = min(WIDTH, max(bounds.x0, bounds.x1) + 2)
        upper = max(0, min(bounds.y0, bounds.y1) - 2)
        lower = min(HEIGHT, max(bounds.y0, bounds.y1) + 2)
        x, y = left / WIDTH, 1 - lower / HEIGHT
        # As duas dimensões da área clicável escalam com a largura da figura.
        w, h = (right - left) / WIDTH, (lower - upper) / WIDTH
        wrapper += [
            f'% {artist.get_text()}',
            r'\node[anchor=south west,inner sep=0pt,outer sep=0pt,overlay] '
            + f'at ({x:.7f},{y:.7f}) {{%',
            '  ' + r'\hyperlink{cite.' + key + r'}{\phantom{\rule{'
            + f'{w:.7f}' + r'\textwidth}{' + f'{h:.7f}' + r'\textwidth}}}};',
        ]
    wrapper += [r'\end{scope}', r'\end{tikzpicture}', '']
    (OUT / 'mapa_revisao_bibliografica.tex').write_text('\n'.join(wrapper), encoding='utf-8')
    source = OUT / 'mapa_revisao_bibliografica.svg'
    fig.savefig(source, metadata={
        'Date': None,
        'Title': 'Organização dos trabalhos da revisão bibliográfica',
        'Description': f'Mapa conceitual de {len(articles)} trabalhos: refinamento integrado ou específico do modelo e quatro ramos externos, incluindo logits e probabilidades; as bases dos três refinadores são marcadas por círculos.',
    })
    plt.close(fig)
    # Acrescenta descrição acessível sem rasterizar ou converter os textos em caminhos.
    svg = source.read_text(encoding='utf-8')
    closing_title = svg.index('</title>') + len('</title>')
    svg = svg[:closing_title] + '\n <desc>Mapa que distingue refinamento integrado ou específico do modelo de quatro ramos externos. U-Net, HRNet e OCR são as bases dos produtores das máscaras iniciais usadas no TCC. ResUNet-a, BsiNet, SEANet e TSANet compõem o grupo de delimitação de parcelas com aprendizagem de fronteiras, ligado por linha tracejada à produção inicial. Ambos os grupos incluem trabalhos agrícolas; a separação explicita seu papel no estudo. Imagem e máscara alimentam redes neurais convolucionais, difusão e aprendizagem contrastiva ou prompts para modelos fundacionais. Um quarto ramo recebe logits ou probabilidades exportados pelo produtor, sem integrar sua arquitetura, e contém DenseCRF e PatchRefineNet. Os quatro ramos levam à máscara refinada. Linhas tracejadas indicam relações bibliográficas. Círculos identificam CascadePSP, SegRefiner e SAMRefiner, que fundamenta a variante prevista com HyperFree.</desc>' + svg[closing_title:]
    # O backend SVG inclui espaços finais nos caminhos; normaliza o artefato.
    svg = '\n'.join(line.rstrip() for line in svg.splitlines()) + '\n'
    source.write_text(svg, encoding='utf-8')
    if any(element.tag.endswith('image') for element in ET.parse(source).getroot().iter()):
        raise ValueError('A figura deve ser inteiramente vetorial.')
    svg_to_pdf(source, source.with_suffix('.pdf'))
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(['pdftoppm', '-scale-to', '1800', '-singlefile', '-png',
                        str(source.with_suffix('.pdf')), str(args.preview_dir / source.stem)], check=True)
    print(f'Mapa conceitual com {len(articles)} artigos; SVG, PDF e camada LaTeX com links gerados em {OUT}.')


if __name__ == '__main__':
    main()

