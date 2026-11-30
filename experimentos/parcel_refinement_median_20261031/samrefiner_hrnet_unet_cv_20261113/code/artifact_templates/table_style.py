"""Append exact before/after metrics to the existing BCE+Edge panel bundle."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from parcel_mixed.campaign import read, verify_seal

OUT = Path(__file__).resolve().parent
CASE = Path('/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_mixed_losses_20261111/cases/bce_edge')
PRODUCERS = ('hrnet', 'unet2d')
METRICS = [('iou', 'IoU'), ('boundary_iou', 'Boundary IoU'), ('precision', 'Precisão'),
           ('recall', 'Recall'), ('ap', 'AP50'), ('ar', 'AR50')]
NAVY, GREEN, RED = '#173247', '#167459', '#b23b5b'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def number(value, signed=False):
    return (f'{value:+.3f}' if signed else f'{value:.3f}').replace('.', ',')


def style_table(axis, rows, labels, widths):
    axis.set_axis_off()
    table = axis.table(cellText=rows, colLabels=labels, colWidths=widths, cellLoc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor('#dbe3e9')
        cell.set_linewidth(.6)
        if row == 0:
            cell.set_facecolor(NAVY)
            cell.get_text().set_color('white')
            cell.get_text().set_weight('bold')
        else:
            cell.set_facecolor('#f0f4f7' if row % 2 else 'white')
            cell.get_text().set_color(NAVY)
            if column == 0:
                cell.get_text().set_ha('left')
                cell.PAD = .08
            if column in (2, 5):
                cell.get_text().set_weight('bold')
            if column in (3, 6):
                text = cell.get_text().get_text()
                cell.get_text().set_color(RED if text.startswith('-') else GREEN)
                cell.get_text().set_weight('bold')
    return table


def group_headers(fig, y, left=.045, width=.91):
    for begin, end, name in [(.22, .61, 'Coarse da HRNet'), (.61, 1., 'Coarse da U-Net2D')]:
        fig.text(left + width * (begin + end) / 2, y, name, ha='center', fontsize=13, weight='bold', color=NAVY)
        fig.add_artist(plt.Line2D([left + width * begin + .004, left + width * end - .004], [y-.012, y-.012],
                                 transform=fig.transFigure, color='#bac9d3', lw=1))


def main():
    panel = read(OUT / 'provenance.json')
    assert panel['model']['loss'] == 'bce_edge'
    for filename, expected in panel['output_sha256'].items():
        assert sha(OUT / filename) == expected, filename
    values, input_hashes = {}, {}
    for producer in PRODUCERS:
        run = CASE / 'test' / producer
        verify_seal(run, CASE)
        result = read(run / 'summary.json')
        assert result['patches'] == 496 and result['checkpoint_epoch'] == panel['model']['checkpoint_epoch']
        assert result['checkpoint_sha256'] == panel['model']['checkpoint_sha256']
        assert result['primary_ap50_own'] == result['metrics']['refined']['ap']
        values[producer] = {key: dict(before=result['metrics']['coarse'][key]*100,
                                     after=result['metrics']['refined'][key]*100,
                                     delta_pp=(result['metrics']['refined'][key]-result['metrics']['coarse'][key])*100)
                            for key, _ in METRICS}
        input_hashes[str(run / 'summary.json')] = sha(run / 'summary.json')
        input_hashes[str(run / 'completion.json')] = sha(run / 'completion.json')
    input_hashes[str(OUT / 'provenance.json')] = sha(OUT / 'provenance.json')
    rows = []
    for key, label in METRICS:
        row = [label]
        for producer in PRODUCERS:
            entry = values[producer][key]
            row.extend([number(entry['before']), number(entry['after']), number(entry['delta_pp'], signed=True)])
        rows.append(row)
    patch_rows, patch_values = [], []
    for record in panel['patches']:
        row, raw = [str(record['id'])], dict(patch_id=record['id'])
        for producer in PRODUCERS:
            before = record['metrics'][producer + '_before']['iou'] * 100
            after = record['metrics'][producer + '_after']['iou'] * 100
            row.extend([number(before), number(after), number(after-before, signed=True)])
            raw[producer] = dict(before=before, after=after, delta_pp=after-before)
        patch_rows.append(row)
        patch_values.append(raw)
    fig = plt.figure(figsize=(16, 10.5), facecolor='white')
    fig.text(.5, .966, 'Antes e depois do refinamento com BCE + Edge', ha='center', va='top',
             fontsize=23, weight='bold', color=NAVY)
    fig.text(.5, .922, 'CascadePSP de 10 bandas | Checkpoint da época 2 | HRNet e U-Net2D', ha='center',
             fontsize=12, color='#526474')
    fig.text(.045, .873, 'Fold 5 completo - 496 patches', fontsize=16, weight='bold', color=NAVY)
    group_headers(fig, .822)
    headers = ['Métrica', 'Antes (%)', 'Depois (%)', 'Δ (p.p.)', 'Antes (%)', 'Depois (%)', 'Δ (p.p.)']
    style_table(fig.add_axes([.045, .49, .91, .30]), rows, headers, [.22] + [.13]*6)
    fig.text(.045, .458, 'AP50 refinado usa a confiança do Cascade. Diferenças calculadas a partir dos valores sem arredondamento.',
             fontsize=10, color='#526474')
    fig.text(.045, .405, 'Quatro patches dos painéis - IoU', fontsize=16, weight='bold', color=NAVY)
    group_headers(fig, .363)
    patch_headers = ['Patch', 'Antes (%)', 'Depois (%)', 'Δ (p.p.)', 'Antes (%)', 'Depois (%)', 'Δ (p.p.)']
    style_table(fig.add_axes([.045, .12, .91, .21]), patch_rows, patch_headers, [.22] + [.13]*6)
    fig.text(.5, .073, 'Patches sorteados por quartil de cobertura agrícola, sem usar as predições na seleção. Semente 20261111.',
             ha='center', fontsize=10, color='#526474')
    fig.text(.5, .043, 'Treino nos folds 1-3, validação no 4 e teste no 5. Coarses OOF existentes, conforme o protocolo do experimento.',
             ha='center', fontsize=10, color='#526474')
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / ('tabela_metricas.' + extension), dpi=200, facecolor='white')
    fig.savefig(OUT / 'tabela_metricas_preview.png', dpi=100, facecolor='white')
    plt.close(fig)
    block = '\n<!-- bce-edge-metrics -->\n\n## Métricas gerais antes e depois\n\n'
    block += 'Fold 5 completo com 496 patches. Valores em porcentagem e diferenças em pontos percentuais. AP50 refinado usa confiança própria do Cascade.\n\n'
    block += '| Métrica | HRNet antes | HRNet depois | Δ | U-Net2D antes | U-Net2D depois | Δ |\n'
    block += '|---|---:|---:|---:|---:|---:|---:|\n'
    block += '\n'.join('| ' + ' | '.join(row) + ' |' for row in rows) + '\n\n'
    block += '[Tabela em PNG](tabela_metricas.png) · [Tabela em PDF](tabela_metricas.pdf) · [Tabela e painéis em um PDF](paineis_e_metricas.pdf)\n\n'
    block += 'Para reproduzir o conjunto, executar `generate_panel.py` e depois `generate_metrics.py`, e unir os PDFs da tabela, painel completo e painel ampliado nessa ordem.\n'
    readme = OUT / 'README.md'
    readme.write_text(readme.read_text().split('\n<!-- bce-edge-metrics -->')[0].rstrip() + '\n' + block)
    metadata = dict(created_at=datetime.now(timezone.utc).isoformat(), inputs_sha256=input_hashes,
                    checkpoint_sha256=panel['model']['checkpoint_sha256'], metrics=values, patches=patch_values,
                    script_sha256=sha(__file__),
                    outputs_sha256={path.name: sha(path) for path in OUT.glob('tabela_metricas*') if path.is_file()})
    (OUT / 'metrics_provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(dict(output=str(OUT), patches=[r['patch_id'] for r in patch_values], metrics=values), indent=2))


if __name__ == '__main__':
    main()
