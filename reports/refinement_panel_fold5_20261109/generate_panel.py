"""Reproduce the four-patch qualitative panel from sealed, existing predictions."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
from scipy.signal import convolve2d


ROOT = Path('/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031')
CASCADE = ROOT/'cascade_agnostic_v2_60_20261109'
SEGREFINER = {key: ROOT/f'segrefiner_v2_{key}_fold5_20261108' for key in ('hrnet', 'unet2d')}
OUT = Path(__file__).resolve().parent
SEED = 42
COLORS = dict(background='#142331', tp='#51b893', fp='#f2aa46', fn='#e46d96', void='#a2aab3', roi='#48d5f4')
LABELS = dict(hrnet='HRNet', unet2d='U-Net2D')
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.file_digest(Path(p).open('rb'), 'sha256').hexdigest()
files = {}


def load_verified(path, expected):
    path = Path(path)
    got = sha(path)
    if got != expected:
        raise ValueError(f'Artifact changed: {path}')
    files[str(path)] = got
    return np.load(path, allow_pickle=False)


def rgb(raw):
    image = raw[[2, 1, 0]].astype(np.float32)
    low, high = np.percentile(image, [2, 98], axis=(1, 2), keepdims=True)
    return np.clip((image-low)/np.maximum(high-low, 1e-6), 0, 1).transpose(1, 2, 0)


def color(name):
    return np.asarray(matplotlib.colors.to_rgb(COLORS[name]))


def error_image(mask, encoded):
    valid = encoded != 19
    truth = encoded == 1
    canvas = np.broadcast_to(color('background'), (*encoded.shape, 3)).copy()
    canvas[mask & truth & valid] = color('tp')
    canvas[mask & ~truth & valid] = color('fp')
    canvas[~mask & truth & valid] = color('fn')
    canvas[~valid] = color('void')
    return canvas


def iou(mask, encoded):
    pred = mask & (encoded != 19)
    truth = (encoded == 1) & (encoded != 19)
    union = int((pred | truth).sum())
    return int((pred & truth).sum())/union if union else 1.


def choose_roi(changes, size=48):
    size = min(size, *changes.shape)
    counts = convolve2d(changes.astype(np.int32), np.ones((size, size), np.int32), mode='valid')
    y, x = np.unravel_index(int(counts.argmax()), counts.shape)
    return [int(x), int(y), int(size), int(size)]


def draw(records, zoom=False):
    fig, axes = plt.subplots(4, 8, figsize=(24, 13.5))
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=.048, right=.995, top=.835, bottom=.102, wspace=.10, hspace=.28)
    title = 'Antes e depois do refinamento' + (' · regiões ampliadas' if zoom else ' · quatro patches do fold 5')
    fig.text(.5, .975, title, ha='center', va='top', fontsize=24, weight='bold', color='#173247')
    fig.text(.5, .936, 'Coarses reais de HRNet e U-Net2D  |  Refinadores treinados com coarses sintéticas  |  10 bandas',
             ha='center', fontsize=13, color='#526474')
    titles = ['Imagem RGB', 'Referência', 'Antes', 'SegRefiner', 'CascadePSP', 'Antes', 'SegRefiner', 'CascadePSP']
    for lo, hi, label in [(0, 1, 'Imagem e alvo'), (2, 4, 'Coarse da HRNet'), (5, 7, 'Coarse da U-Net2D')]:
        p, q = axes[0, lo].get_position(), axes[0, hi].get_position()
        fig.text((p.x0+q.x1)/2, .887, label, ha='center', fontsize=15, weight='bold', color='#173247')
        fig.add_artist(plt.Line2D([p.x0, q.x1], [.873, .873], transform=fig.transFigure, color='#bac9d3', lw=1))
    for j, title in enumerate(titles):
        axes[0, j].set_title(title, fontsize=12, color='#173247', pad=9)
    for row, record in enumerate(records):
        encoded = record['encoded']
        masks = record['masks']
        images = [record['rgb'], error_image(encoded == 1, encoded)]
        order = ['hrnet_before', 'hrnet_segrefiner', 'hrnet_cascade', 'unet2d_before', 'unet2d_segrefiner', 'unet2d_cascade']
        images.extend(error_image(masks[k], encoded) for k in order)
        x, y, w, h = record['roi']
        for col, (ax, image) in enumerate(zip(axes[row], images)):
            if zoom:
                image = image[y:y+h, x:x+w]
            ax.imshow(image, interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color('#dae2e8'); spine.set_linewidth(.7)
            if not zoom:
                ax.add_patch(Rectangle((x-.5, y-.5), w, h, fill=False, ec=COLORS['roi'], lw=.8))
            if col >= 2:
                value = 100*record['metrics'][order[col-2]]['iou']
                ax.text(.5, -.035, f'IoU {value:.2f}%'.replace('.', ','), transform=ax.transAxes,
                        ha='center', va='top', fontsize=10, color='#304b60', clip_on=False)
        first = axes[row, 0].get_position()
        fig.text(.006, (first.y0+first.y1)/2, f'Patch\n{record["id"]}', ha='left', va='center',
                 fontsize=12, weight='bold', color='#173247')
    handles = [Patch(facecolor=COLORS[k], label=label) for k, label in [
        ('tp', 'Parcela correta'), ('fp', 'Falso positivo'), ('fn', 'Falso negativo'), ('void', 'Área ignorada')]]
    if not zoom:
        handles.append(Patch(facecolor='none', edgecolor=COLORS['roi'], label='Região ampliada'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.52, .046), ncol=len(handles),
               frameon=False, fontsize=12, handlelength=1.3, columnspacing=2)
    note = ('Mesmos patches e máscaras do painel completo; as ampliações destacam onde os refinadores alteraram mais pixels.'
            if zoom else 'Mesmos quatro patches para os dois produtores; seleção por cobertura agrícola da referência, sem usar os resultados dos modelos.')
    fig.text(.52, .029, note, ha='center', fontsize=10, color='#526474')
    fig.text(.52, .011, 'IoU calculada no patch inteiro; margem é fundo e pixels void são ignorados. SegRefiner: época 18; CascadePSP: época 43.',
             ha='center', fontsize=10, color='#526474')
    name = 'painel_ampliado' if zoom else 'painel_completo'
    fig.savefig(OUT/f'{name}.png', dpi=200, facecolor='white')
    fig.savefig(OUT/f'{name}.pdf', facecolor='white')
    fig.savefig(OUT/f'{name}_preview.png', dpi=90, facecolor='white')
    plt.close(fig)


def main():
    summary = read(CASCADE/'summary.json')
    assert summary['status'] == 'completed' and summary['training']['completed_epoch'] == 60
    assert {r['checkpoint_sha256'] for r in summary['tests'].values()} == {summary['training']['best_checkpoint_sha256']}
    rows = read(CASCADE/'split_manifest.json')['test']
    assert len(rows) == 496 and all(r['fold'] == 5 for r in rows)
    proofs = {key: read(CASCADE/f'test/{key}/data_provenance.json') for key in LABELS}
    export_seals = {key: read(CASCADE/f'test/{key}/completion.json') for key in LABELS}
    seg_seals = {key: read(SEGREFINER[key]/'completion.json') for key in LABELS}
    seg_proofs = {key: read(SEGREFINER[key]/'data_provenance.json') for key in LABELS}
    for key in LABELS:
        assert read(SEGREFINER[key]/'rows.json') == rows
    cache = Path(proofs['hrnet']['coarse_run'])
    selection = []
    for row in rows:
        relative = f'inputs/targets/{row["patch_id"]}.npy'
        encoded = load_verified(cache/relative, proofs['hrnet']['files'][relative])
        valid = encoded != 19
        fraction = float((encoded[valid] == 1).mean()) if valid.any() else 0.
        if valid.mean() >= .8 and .05 <= fraction <= .95:
            selection.append((fraction, int(row['patch_id'])))
    selection.sort()
    rng = np.random.default_rng(SEED)
    groups = np.array_split(np.arange(len(selection)), 4)
    chosen = [selection[int(rng.choice(group))] for group in groups]
    records = []
    for coverage, pid in chosen:
        im_rel, gt_rel = f'inputs/images/{pid}.npy', f'inputs/targets/{pid}.npy'
        image = load_verified(cache/im_rel, proofs['hrnet']['files'][im_rel])
        encoded = load_verified(cache/gt_rel, proofs['hrnet']['files'][gt_rel])
        assert image.shape == (10, *encoded.shape) and np.isfinite(image).all()
        masks = {}
        for key in LABELS:
            p = proofs[key]
            coarse_cache = Path(p['coarse_run'])
            for rel in (im_rel, gt_rel):
                assert p['files'][rel] == proofs['hrnet']['files'][rel] == seg_proofs[key]['files'][rel]
                # Verify both producers really point to the same satellite image and target bytes.
                assert sha(coarse_cache/rel) == p['files'][rel]
            rel = f'coarse/official_out_of_fold/masks/{pid}.npy'
            assert p['files'][rel] == seg_proofs[key]['files'][rel]
            masks[key+'_before'] = load_verified(coarse_cache/rel, p['files'][rel]).astype(bool)
            rel = f'evaluation/masks/{pid}.npy'
            masks[key+'_cascade'] = load_verified(CASCADE/f'test/{key}'/rel, export_seals[key]['files'][rel]).astype(bool)
            masks[key+'_segrefiner'] = load_verified(SEGREFINER[key]/rel, seg_seals[key]['files'][rel]).astype(bool)
        assert all(m.shape == encoded.shape for m in masks.values())
        changes = np.zeros(encoded.shape, bool)
        metrics = {}
        for key, mask in masks.items():
            count = int(((mask != masks[key.split('_')[0]+'_before']) & (encoded != 19)).sum())
            metrics[key] = dict(iou=iou(mask, encoded), changed_valid_pixels=count)
            if not key.endswith('_before'):
                changes |= (mask != masks[key.split('_')[0]+'_before']) & (encoded != 19)
        roi = choose_roi(changes)
        records.append(dict(id=pid, coverage=coverage, rgb=rgb(image), encoded=encoded,
                            masks=masks, metrics=metrics, roi=roi, changed_pixels_union=int(changes.sum())))
    draw(records)
    draw(records, zoom=True)
    result = dict(created_at=datetime.now(timezone.utc).isoformat(), geographic_fold=5,
        selection=dict(seed=SEED,eligible_patches=len(selection),rule='One seeded random patch from each GT foreground-coverage quartile; valid coverage>=80%; foreground coverage5–95%; no model metrics used'),
        roi_rule='48x48 window maximizing the union of changed valid pixels across both refiners and both producers; illustrative posthoc zoom, not patch selection',
        models=dict(segrefiner_epoch=18,segrefiner_sha256=read(SEGREFINER['hrnet']/'config.json')['checkpoint_sha256'],
                    cascade_epoch=43,cascade_sha256=summary['training']['best_checkpoint_sha256']),
        patches=[{k:v for k,v in r.items() if k not in ('rgb','encoded','masks')} for r in records],
        input_sha256=files,script_sha256=sha(Path(__file__)),
        output_sha256={p.name:sha(p) for p in OUT.glob('painel_*') if p.is_file()})
    (OUT/'provenance.json').write_text(json.dumps(result, indent=2)+'\n')
    lines=['# Antes/depois: quatro patches reais do fold 5','',
           'Painel completo com os mesmos quatro patches para HRNet e U-Net2D. Cada linha mostra RGB, referência, coarse original e resultados SegRefiner/CascadePSP para os dois produtores. Refinadores de dez bandas treinados e selecionados com coarses sintéticas; nenhum novo treino ou ajuste foi executado.','',
           'Cores: verde = parcela corretamente predita; laranja = falso positivo; rosa = falso negativo; cinza = void ignorado; fundo escuro = fundo correto. Na referência, verde indica parcela. Os retângulos ciano delimitam as regiões ampliadas.','',
           'Seleção reproduzível (seed42): um patch aleatório de cada quartil de cobertura agrícola do GT, entre patches com pelo menos80% de pixels válidos e cobertura agrícola entre5% e95%. As predições não participam dessa seleção. Ampliações48×48 destacam regiões com maior quantidade de alterações dos modelos; esse recorte é diagnóstico, não uma medida de desempenho geral. IoU anotada é sempre do patch inteiro.','',
           '| Patch | Cobertura agrícola (%) | HRNet IoU | + SegRefiner | + CascadePSP | U-Net2D IoU | + SegRefiner | + CascadePSP |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in records:
        order=['hrnet_before','hrnet_segrefiner','hrnet_cascade','unet2d_before','unet2d_segrefiner','unet2d_cascade']
        vals=[100*r['metrics'][k]['iou'] for k in order]
        lines.append(f'| {r["id"]} | {100*r["coverage"]:.2f} | '+' | '.join(f'{v:.2f}' for v in vals)+' |')
    lines+=['','Arquivos: `painel_completo.png/pdf`, `painel_ampliado.png/pdf`; previews para leitura rápida. `provenance.json` registra seleção, recortes, IoUs, fontes e hashes das imagens/máscaras verificadas. `generate_panel.py` reproduz os painéis usando apenas os exports originais.']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(patches=[r['id'] for r in records], eligible=len(selection), output=str(OUT)),indent=2))


if __name__ == '__main__':
    main()
