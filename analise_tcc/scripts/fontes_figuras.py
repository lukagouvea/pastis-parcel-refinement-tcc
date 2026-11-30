"""Tipografia das figuras, compatível com o pacote lmodern do TCC."""
from pathlib import Path
import subprocess

import matplotlib
from matplotlib import font_manager


def configurar_fontes(*, latex=False):
    """Registra Latin Modern explicitamente, evitando a substituição por DejaVu."""
    for style in ('regular', 'bold', 'italic', 'bolditalic'):
        filename = 'lmroman10-' + style + '.otf'
        found = subprocess.run(
            ['kpsewhich', filename], capture_output=True, text=True, check=True
        ).stdout.strip()
        path = Path(found)
        if not found or not path.is_file():
            raise RuntimeError(f'Fonte do LaTeX não encontrada: {filename}')
        font_manager.fontManager.addfont(path)
    matplotlib.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Latin Modern Roman'],
        'mathtext.fontset': 'cm',
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
        'text.usetex': latex,
    })
    if latex:
        # As fórmulas dos diagramas usam as mesmas fontes TeX do documento.
        matplotlib.rcParams['text.latex.preamble'] = (
            r'\usepackage[T1]{fontenc}\usepackage{lmodern}'
        )
