"""Generate a reproducible fold5 before/after panel from sealed exports."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
from scipy.signal import convolve2d

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from parcel_cascade.preservation import transition_counts
from parcel_mixed.campaign import read, verify_seal

BASE = Path('/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031')
CASE = BASE / 'cascade_mixed_losses_20261111/cases/bce_edge'
OUT = Path(__file__).resolve().parent
SEED = 20261111
PRODUCERS = ('hrnet', 'unet2d')
ORDER = ('hrnet_before', 'hrnet_after', 'unet2d_before', 'unet2d_after')
COLORS = dict(background='#142331', tp='#51b893', fp='#f2aa46', fn='#e46d96', void='#a2aab3', roi='#48d5f4')
FILES = {}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verified_array(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError('Export changed: ' + str(path))
    FILES[str(path)] = actual
    return np.load(path, allow_pickle=False)


def display_rgb(raw):
    bands = raw[[2, 1, 0]].astype(np.float32)
    low, high = np.percentile(bands, [2, 98], axis=(1, 2), keepdims=True)
    return np.clip((bands - low) / np.maximum(high - low, 1e-6), 0, 1).transpose(1, 2, 0)


def error_image(mask, target):
    truth, valid = target == 1, target != 19
    color = lambda key: matplotlib.colors.to_rgb(COLORS[key])
    canvas = np.broadcast_to(color('background'), (*target.shape, 3)).copy()
    canvas[mask & truth & valid] = color('tp')
    canvas[mask & ~truth & valid] = color('fp')
    canvas[~mask & truth & valid] = color('fn')
    canvas[~valid] = color('void')
    return canvas


def iou(mask, target):
    prediction = mask & (target != 19)
    truth = target == 1
    union = int((prediction | truth).sum())
    return int((prediction & truth).sum()) / union if union else 1.


def choose_roi(changes, size=48):
    size = min(size, *changes.shape)
    counts = convolve2d(changes.astype(np.int32), np.ones((size, size), np.int32), mode='valid')
    y, x = np.unravel_index(int(counts.argmax()), counts.shape)
    return [int(x), int(y), size, size]


def draw(records, epoch, zoom=False):
    fig, axes = plt.subplots(len(records), 6, figsize=(20, 13.5), squeeze=False)
    fig.subplots_adjust(left=.065, right=.995, top=.835, bottom=.102, wspace=.12, hspace=.27)
    suffix = 'regiões ampliadas' if zoom else 'quatro patches do fold 5'
    fig.text(.52, .975, 'CascadePSP com BCE + Edge · ' + suffix, ha='center', va='top',
             fontsize=22, weight='bold', color='#173247')
    fig.text(.52, .935, '10 bandas  |  Treino com 80% coarses reais e 20% sintéticas fortes  |  Mesmo refinador nos dois produtores',
             ha='center', fontsize=12, color='#526474')
    for lo, hi, label in [(0, 1, 'Imagem e alvo'), (2, 3, 'Coarse da HRNet'), (4, 5, 'Coarse da U-Net2D')]:
        left, right = axes[0, lo].get_position(), axes[0, hi].get_position()
        fig.text((left.x0 + right.x1) / 2, .886, label, ha='center', fontsize=14, weight='bold', color='#173247')
        fig.add_artist(plt.Line2D([left.x0, right.x1], [.872, .872], transform=fig.transFigure,
                                 color='#bac9d3', lw=1))
    for axis, title in zip(axes[0], ['Imagem RGB', 'Referência', 'Antes', 'Depois · BCE + Edge', 'Antes', 'Depois · BCE + Edge']):
        axis.set_title(title, fontsize=12, color='#173247', pad=9)
    for row, record in enumerate(records):
        target = record['target']
        images = [record['rgb'], error_image(target == 1, target)]
        images += [error_image(record['masks'][key], target) for key in ORDER]
        x, y, width, height = record['roi']
        for column, (axis, image) in enumerate(zip(axes[row], images)):
            axis.imshow(image[y:y+height, x:x+width] if zoom else image, interpolation='nearest')
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color('#dae2e8')
                spine.set_linewidth(.7)
            if not zoom:
                axis.add_patch(Rectangle((x-.5, y-.5), width, height, fill=False, ec=COLORS['roi'], lw=.9))
            if column >= 2:
                value = record['metrics'][ORDER[column-2]]['iou'] * 100
                axis.text(.5, -.035, f'IoU {value:.2f}%'.replace('.', ','), transform=axis.transAxes,
                          ha='center', va='top', fontsize=10, color='#304b60', clip_on=False)
        position = axes[row, 0].get_position()
        fig.text(.008, (position.y0 + position.y1)/2, f'Patch\n{record["id"]}', ha='left', va='center',
                 fontsize=12, weight='bold', color='#173247')
    legend = [Patch(facecolor=COLORS[key], label=label) for key, label in [
        ('tp', 'Parcela correta'), ('fp', 'Falso positivo'), ('fn', 'Falso negativo'), ('void', 'Área ignorada')]]
    if not zoom:
        legend.append(Patch(facecolor='none', edgecolor=COLORS['roi'], label='Região ampliada'))
    fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.53, .047), ncol=len(legend), frameon=False,
               fontsize=11, handlelength=1.3, columnspacing=1.8)
    note = ('As ampliações destacam a janela com mais alterações dos dois produtores.' if zoom else
            'Um patch sorteado de cada quartil de cobertura agrícola, sem usar métricas ou predições na seleção.')
    fig.text(.53, .029, note, ha='center', fontsize=10, color='#526474')
    fig.text(.53, .011, f'IoU do patch inteiro, inclusive no painel ampliado. Margem como fundo; void ignorado. Checkpoint da época {epoch}.',
             ha='center', fontsize=10, color='#526474')
    name = 'painel_ampliado' if zoom else 'painel_completo'
    fig.savefig(OUT / (name + '.png'), dpi=200, facecolor='white')
    fig.savefig(OUT / (name + '.pdf'), facecolor='white')
    fig.savefig(OUT / (name + '_preview.png'), dpi=90, facecolor='white')
    plt.close(fig)


def main():
    config = read(CASE / 'config.json')
    assert config['training']['loss'] == 'bce_edge'
    verify_seal(CASE / 'training', CASE)
    training = read(CASE / 'training/summary.json')
    assert training['loss'] == 'bce_edge' and training['best_epoch'] == 2
    proofs = read(CASE / 'test_input_provenance.json')['producers']
    rows = read(CASE / 'split_manifest.json')['test']
    assert len(rows) == 496 and all(row['fold'] == 5 for row in rows)
    tests, seals, patch_metrics = {}, {}, {}
    for producer in PRODUCERS:
        run = CASE / 'test' / producer
        verify_seal(run, CASE)
        tests[producer] = read(run / 'summary.json')
        assert tests[producer]['checkpoint_sha256'] == training['best_checkpoint_sha256']
        assert tests[producer]['patches'] == len(rows)
        seals[producer] = read(run / 'completion.json')['files']
        patch_metrics[producer] = {row['patch_id']: row for row in read(run / 'evaluation/per_patch.json')}
    cache = Path(config['producers']['hrnet'])
    eligible = []
    for row in rows:
        relative = f'inputs/targets/{row["patch_id"]}.npy'
        target = verified_array(cache / relative, proofs['hrnet'][relative])
        valid = target != 19
        coverage = float((target[valid] == 1).mean()) if valid.any() else 0.
        if valid.mean() >= .8 and .05 <= coverage <= .95:
            eligible.append((coverage, int(row['patch_id'])))
    eligible.sort()
    groups = np.array_split(np.arange(len(eligible)), 4)
    assert all(len(group) for group in groups)
    rng = np.random.default_rng(SEED)
    chosen = [eligible[int(rng.choice(group))] for group in groups]
    records = []
    for coverage, patch_id in chosen:
        image_path = f'inputs/images/{patch_id}.npy'
        target_path = f'inputs/targets/{patch_id}.npy'
        raw = verified_array(cache / image_path, proofs['hrnet'][image_path])
        target = verified_array(cache / target_path, proofs['hrnet'][target_path])
        assert raw.shape == (10, *target.shape) and np.isfinite(raw).all()
        masks, metrics, transitions = {}, {}, {}
        changed = np.zeros(target.shape, bool)
        for producer in PRODUCERS:
            producer_cache = Path(config['producers'][producer])
            for relative in [image_path, target_path]:
                assert proofs[producer][relative] == proofs['hrnet'][relative]
                assert sha(producer_cache / relative) == proofs[producer][relative]
            before_path = f'coarse/official_out_of_fold/masks/{patch_id}.npy'
            after_path = f'evaluation/masks/{patch_id}.npy'
            before = verified_array(producer_cache / before_path, proofs[producer][before_path])
            after = verified_array(CASE / 'test' / producer / after_path, seals[producer][after_path])
            assert before.shape == after.shape == target.shape
            assert np.isin(before, [0, 1]).all() and np.isin(after, [0, 1]).all()
            before, after = before.astype(bool), after.astype(bool)
            for stage, mask, side in [('before', before, 'coarse'), ('after', after, 'refined')]:
                key = producer + '_' + stage
                masks[key] = mask
                value = iou(mask, target)
                assert np.isclose(value, patch_metrics[producer][patch_id][side]['iou'], atol=1e-12, rtol=0)
                metrics[key] = dict(iou=value, boundary_iou=patch_metrics[producer][patch_id][side]['boundary_iou'])
            transitions[producer] = transition_counts(before, after, target)
            for key in ['changed_valid_pixels', 'fixed_errors', 'introduced_errors']:
                assert transitions[producer][key] == patch_metrics[producer][patch_id][key]
            changed |= (before != after) & (target != 19)
        records.append(dict(id=patch_id, coverage=coverage, rgb=display_rgb(raw), target=target,
                            masks=masks, metrics=metrics, transitions=transitions, roi=choose_roi(changed)))
    draw(records, training['best_epoch'])
    draw(records, training['best_epoch'], zoom=True)
    metadata = dict(created_at=datetime.now(timezone.utc).isoformat(), geographic_fold=5,
        model=dict(loss='bce_edge', checkpoint_epoch=training['best_epoch'], checkpoint_sha256=training['best_checkpoint_sha256']),
        selection=dict(seed=SEED, eligible_patches=len(eligible),
                       rule='One random patch per GT coverage quartile; >=80% valid pixels, 5–95% foreground; no predictions or metrics used'),
        roi_rule='48x48 window maximizing changed valid pixels across both producers; diagnostic posthoc zoom',
        patches=[{key: value for key, value in record.items() if key not in ['rgb', 'target', 'masks']} for record in records],
        input_sha256=FILES, script_sha256=sha(__file__),
        output_sha256={path.name: sha(path) for path in OUT.glob('painel_*') if path.is_file()})
    (OUT / 'provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    lines = ['# Cascade BCE + Edge no fold 5', '',
        'Quatro patches sorteados, com imagem RGB, referência e máscaras antes/depois para HRNet e U-Net2D. O refinador usa dez bandas e o checkpoint da época 2.', '',
        f'Semente {SEED}. Um patch aleatório por quartil de cobertura agrícola, entre patches com pelo menos 80% de pixels válidos e cobertura de 5% a 95%. A seleção usa apenas a referência.', '',
        'Verde indica parcela correta, laranja falso positivo, rosa falso negativo e cinza void. Os retângulos ciano mostram a região ampliada. O zoom destaca a janela de 48×48 com mais alterações, e a IoU anotada continua sendo do patch inteiro.', '',
        '| Patch | Cobertura (%) | HRNet antes | HRNet depois | U-Net2D antes | U-Net2D depois |',
        '|---|---:|---:|---:|---:|---:|']
    for record in records:
        values = [record['metrics'][key]['iou'] * 100 for key in ORDER]
        lines.append(f'| {record["id"]} | {100*record["coverage"]:.2f} | ' + ' | '.join(f'{v:.2f}' for v in values) + ' |')
    lines += ['', 'As máscaras exportadas, imagens e alvos foram conferidos por hash. As IoUs e as contagens de alterações foram conferidas com os resultados originais por patch.', '',
              'Arquivos completos e ampliados em PNG/PDF, com previews. O gerador e a proveniência permitem reproduzir o painel.']
    (OUT / 'README.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(patches=[r['id'] for r in records], eligible=len(eligible), output=str(OUT)), indent=2))


if __name__ == '__main__':
    main()
