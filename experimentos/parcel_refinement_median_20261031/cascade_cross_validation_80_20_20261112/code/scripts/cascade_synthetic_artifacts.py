"""Tables and verified qualitative panels for synthetic-only Cascade BCE+Edge."""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from parcel_cascade import agnostic as training
from parcel_cascade.preservation import transition_counts
from parcel_hrnet.engine import digest, save_json
from parcel_segrefiner.metrics import PairedMetrics

PRODUCERS = {'HRNet': 'hrnet', 'U-Net2D': 'unet2d'}
METRICS = [('iou', 'IoU'), ('boundary_iou', 'Boundary IoU'), ('precision', 'Precisão'),
           ('recall', 'Recall'), ('ap', 'AP50'), ('ar', 'AR50')]
SEED = 20261111


def load_renderer(root, name):
    path = root / 'code/artifact_templates' / (name + '.py')
    specification = importlib.util.spec_from_file_location('synthetic_' + name, path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def verify_artifacts(root):
    root = Path(root)
    run = root / 'visuals'
    proof = training.read(run / 'completion.json')
    if proof['source_sha256'] != digest(root / 'source_provenance.json'):
        raise ValueError('Visual artifact source changed')
    selected = training.read(root / 'training/summary.json')
    if proof['checkpoint_sha256'] != selected['best_checkpoint_sha256']:
        raise ValueError('Visual artifacts use a different checkpoint')
    for name, expected in proof['files'].items():
        if digest(run / name) != expected:
            raise ValueError('Visual artifact changed: ' + name)
    metadata = training.read(run / 'metrics.json')
    for path, expected in metadata['input_sha256'].items():
        if digest(path) != expected:
            raise ValueError('Visual input changed: ' + path)
    return training.read(run / 'summary.json')


def render_tables(output, render, results, records, epoch):
    values = {}
    rows = []
    for producer, result in results.items():
        values[producer] = {}
        for key, label in METRICS:
            before = 100 * result['metrics']['coarse'][key]
            after = 100 * result['metrics']['refined'][key]
            values[producer][key] = dict(before=before, after=after, delta_pp=after-before)
    for key, label in METRICS:
        row = [label]
        for producer in PRODUCERS.values():
            entry = values[producer][key]
            row.extend([render.number(entry['before']), render.number(entry['after']), render.number(entry['delta_pp'], signed=True)])
        rows.append(row)
    patch_rows = []
    for record in records:
        row = [str(record['id'])]
        for producer in PRODUCERS.values():
            before = record['metrics'][producer + '_before']['iou'] * 100
            after = record['metrics'][producer + '_after']['iou'] * 100
            row.extend([render.number(before), render.number(after), render.number(after-before, signed=True)])
        patch_rows.append(row)
    fig = plt.figure(figsize=(16, 10.5), facecolor='white')
    fig.text(.5, .966, 'Cascade sintético com BCE + Edge - antes e depois', ha='center', va='top',
             fontsize=23, weight='bold', color=render.NAVY)
    fig.text(.5, .922, f'10 bandas | Treino e validação com coarses sintéticas | Checkpoint da época {epoch}',
             ha='center', fontsize=12, color='#526474')
    patches = results['hrnet']['patches']
    fig.text(.045, .873, f'Fold 5 completo - {patches} patches', fontsize=16, weight='bold', color=render.NAVY)
    render.group_headers(fig, .822)
    headers = ['Métrica', 'Antes (%)', 'Depois (%)', 'Δ (p.p.)', 'Antes (%)', 'Depois (%)', 'Δ (p.p.)']
    render.style_table(fig.add_axes([.045, .49, .91, .30]), rows, headers, [.22] + [.13]*6)
    fig.text(.045, .458, 'AP50 refinado usa confiança do Cascade. Diferenças calculadas antes do arredondamento.',
             fontsize=10, color='#526474')
    fig.text(.045, .405, 'Quatro patches dos painéis - IoU', fontsize=16, weight='bold', color=render.NAVY)
    render.group_headers(fig, .363)
    render.style_table(fig.add_axes([.045, .12, .91, .21]), patch_rows,
                       ['Patch'] + headers[1:], [.22] + [.13]*6)
    fig.text(.5, .073, 'Um patch sorteado por quartil de cobertura agrícola, sem usar predições. Semente 20261111.',
             ha='center', fontsize=10, color='#526474')
    fig.text(.5, .043, 'Treino nos folds 1-3, validação sintética no 4 e teste com HRNet e U-Net2D no 5.',
             ha='center', fontsize=10, color='#526474')
    fig.savefig(output / 'tabela_metricas.png', dpi=200, facecolor='white')
    fig.savefig(output / 'tabela_metricas.pdf', facecolor='white')
    fig.savefig(output / 'tabela_metricas_preview.png', dpi=100, facecolor='white')
    plt.close(fig)
    return values, rows, patch_rows


def generate_artifacts(root):
    root = Path(root)
    selected = training.verify_training(root)
    settings = training.read(root / 'config.json')
    if selected.get('loss', 'bce') != 'bce_edge':
        raise ValueError('This artifact bundle requires synthetic BCE+Edge training')
    from scripts.run_cascade_agnostic import verify_evaluation
    results = {producer: verify_evaluation(root, label) for label, producer in PRODUCERS.items()}
    output = root / 'visuals'
    if (output / 'completion.json').exists():
        return verify_artifacts(root)
    output.mkdir(exist_ok=True)
    panel, render = load_renderer(root, 'panel'), load_renderer(root, 'metrics')
    panel.OUT = output
    inputs = {}

    def array(path, expected):
        if digest(path) != expected:
            raise ValueError('Input array changed: ' + str(path))
        inputs[str(path)] = expected
        return np.load(path, allow_pickle=False)

    proofs = {producer: training.read(root / 'test' / producer / 'data_provenance.json') for producer in PRODUCERS.values()}
    seals = {producer: training.read(root / 'test' / producer / 'completion.json')['files'] for producer in PRODUCERS.values()}
    common = training.read(root / 'test_data_provenance.json')['files']
    cache = Path(proofs['hrnet']['coarse_run'])
    rows = training.read(root / 'split_manifest.json')['test']
    eligible = []
    for row in rows:
        relative = f'inputs/targets/{row["patch_id"]}.npy'
        target = array(cache / relative, common[relative])
        valid = target != 19
        coverage = float((target[valid] == 1).mean()) if valid.any() else 0.
        if valid.mean() >= .8 and .05 <= coverage <= .95:
            eligible.append((coverage, row['patch_id']))
    eligible.sort()
    groups = np.array_split(np.arange(len(eligible)), 4)
    if any(len(group) == 0 for group in groups):
        raise ValueError('At least four eligible patches required for the panel')
    rng = np.random.default_rng(SEED)
    chosen = [eligible[int(rng.choice(group))] for group in groups]
    records = []
    for coverage, pid in chosen:
        image_path, target_path = f'inputs/images/{pid}.npy', f'inputs/targets/{pid}.npy'
        image = array(cache / image_path, common[image_path])
        target = array(cache / target_path, common[target_path])
        if image.shape != (10, *target.shape) or not np.isfinite(image).all():
            raise ValueError('Invalid ten-band image or target')
        masks, metrics, transitions = {}, {}, {}
        changed = np.zeros(target.shape, bool)
        for producer in PRODUCERS.values():
            source = Path(proofs[producer]['coarse_run'])
            for relative in (image_path, target_path):
                if digest(source / relative) != common[relative]:
                    raise ValueError('Producers must use identical images and targets')
                inputs[str(source / relative)] = common[relative]
            before_path = f'coarse/official_out_of_fold/masks/{pid}.npy'
            before = array(source / before_path, proofs[producer]['files'][before_path])
            probability_path = f'coarse/official_out_of_fold/probabilities/{pid}.npy'
            coarse_probability = array(source / probability_path, proofs[producer]['files'][probability_path])[1]
            run = root / 'test' / producer
            after_path, probability_path = f'evaluation/masks/{pid}.npy', f'evaluation/probabilities/{pid}.npy'
            after = array(run / after_path, seals[producer][after_path])
            probability = array(run / probability_path, seals[producer][probability_path])
            if (before.shape != target.shape or after.shape != target.shape
                    or not np.isin(before, [0, 1]).all() or not np.isin(after, [0, 1]).all()
                    or not np.array_equal(after, probability >= .5)):
                raise ValueError('Invalid exported masks or probabilities')
            before, after = before.astype(bool), after.astype(bool)
            meter = PairedMetrics(settings['base_config']['boundary_tolerance_pixels'])
            meter.update(before, after, target, coarse_probability, probability)
            patch_metrics = meter.compute()
            for stage, side, mask in [('before', 'coarse', before), ('after', 'refined', after)]:
                masks[producer + '_' + stage] = mask
                metrics[producer + '_' + stage] = {key: patch_metrics[side][key] for key, _ in METRICS}
            transitions[producer] = transition_counts(before, after, target)
            changed |= (before != after) & (target != 19)
        records.append(dict(id=pid, coverage=coverage, rgb=panel.display_rgb(image), target=target,
                            masks=masks, metrics=metrics, transitions=transitions, roi=panel.choose_roi(changed)))
    panel.draw(records, selected['best_epoch'])
    panel.draw(records, selected['best_epoch'], zoom=True)
    values, table_rows, patch_rows = render_tables(output, render, results, records, selected['best_epoch'])
    pixel_changes = {}
    for producer, result in results.items():
        metrics = result['metrics']
        changed = metrics['confidence_diagnostics']['changed_valid_pixels']
        original_errors = metrics['coarse']['fp'] + metrics['coarse']['fn']
        remaining_errors = metrics['refined']['fp'] + metrics['refined']['fn']
        net = original_errors - remaining_errors
        if (changed + net) % 2 or abs(net) > changed:
            raise ValueError('Inconsistent binary pixel transition counts')
        pixel_changes[producer] = dict(changed_valid_pixels=changed, fixed_errors=(changed+net)//2,
                                      introduced_errors=(changed-net)//2, net_errors_removed=net)
    with PdfPages(output / 'paineis_e_metricas.pdf') as pdf:
        for filename in ['tabela_metricas.png', 'painel_completo.png', 'painel_ampliado.png']:
            image = plt.imread(output / filename)
            height, width = image.shape[:2]
            fig = plt.figure(figsize=(width/200, height/200))
            axis = fig.add_axes([0, 0, 1, 1])
            axis.imshow(image, interpolation='none')
            axis.set_axis_off()
            pdf.savefig(fig, dpi=200)
            plt.close(fig)
    for producer in PRODUCERS.values():
        for filename in ['summary.json', 'completion.json']:
            path = root / 'test' / producer / filename
            inputs[str(path)] = digest(path)
    metadata = dict(checkpoint_sha256=selected['best_checkpoint_sha256'], checkpoint_epoch=selected['best_epoch'],
                    seed=SEED, input_sha256=inputs, metrics=values, pixel_changes=pixel_changes,
                    patches=[{k: v for k, v in record.items() if k not in ('rgb', 'target', 'masks')} for record in records],
                    patch_selection='Four patches total, one seeded random draw per GT coverage quartile',
                    zoom_selection='48x48 window with most changed valid pixels across both producers')
    save_json(output / 'metrics.json', metadata)
    artifact_summary = dict(status='completed', patch_ids=[record['id'] for record in records],
                  checkpoint_epoch=selected['best_epoch'], checkpoint_sha256=selected['best_checkpoint_sha256'],
                  training_source='synthetic', validation_source='synthetic', loss='bce_edge')
    save_json(output / 'summary.json', artifact_summary)
    lines = ['# Cascade sintético com BCE + Edge', '',
             f'Checkpoint da época {selected["best_epoch"]}, selecionado exclusivamente na validação sintética. Teste no fold 5.', '',
             '| Métrica | HRNet antes | Depois | Δ (p.p.) | U-Net2D antes | Depois | Δ (p.p.) |',
             '|---|---:|---:|---:|---:|---:|---:|']
    lines += ['| ' + ' | '.join(row) + ' |' for row in table_rows]
    lines += ['', 'AP50 refinado usa confiança própria do Cascade. Diferenças calculadas sobre valores sem arredondamento.', '',
              '| Patch | HRNet IoU antes | Depois | Δ | U-Net2D IoU antes | Depois | Δ |',
              '|---|---:|---:|---:|---:|---:|---:|']
    lines += ['| ' + ' | '.join(row) + ' |' for row in patch_rows]
    lines += ['', '| Coarse | Pixels alterados | Corrigidos | Erros novos | Saldo |',
              '|---|---:|---:|---:|---:|']
    for producer, counts in pixel_changes.items():
        keys = ['changed_valid_pixels', 'fixed_errors', 'introduced_errors', 'net_errors_removed']
        lines.append('| ' + producer + ' | ' + ' | '.join(str(counts[key]) for key in keys) + ' |')
    lines += ['', '| Coarse | AP50 original | AP50 refinado próprio | AP50 refinado confiança do produtor |',
              '|---|---:|---:|---:|']
    for producer, result in results.items():
        scores = [100*result['metrics']['coarse']['ap'], 100*result['primary_ap50_own'], 100*result['auxiliary_ap50_coarse']]
        lines.append('| ' + producer + ' | ' + ' | '.join(render.number(value) for value in scores) + ' |')
    lines += ['', 'Quatro patches sorteados por quartil de cobertura agrícola, usando somente GT, semente 20261111.',
              'As ampliações destacam onde houve mais alterações. A IoU anotada se refere ao patch inteiro.', '',
              '[PDF com tabelas e painéis](paineis_e_metricas.pdf) · [Painel completo](painel_completo.png) · [Ampliações](painel_ampliado.png)']
    (output / 'README.md').write_text('\n'.join(lines) + '\n')
    files = {path.name: digest(path) for path in output.iterdir() if path.is_file() and path.name != 'completion.json'}
    save_json(output / 'completion.json', dict(files=files, checkpoint_sha256=selected['best_checkpoint_sha256'],
              source_sha256=digest(root / 'source_provenance.json')))
    verify_artifacts(root)
    return artifact_summary
