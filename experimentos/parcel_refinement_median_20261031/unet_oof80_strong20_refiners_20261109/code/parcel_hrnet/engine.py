from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.tensorboard import SummaryWriter

from .data import FOLDS, PastisDataset, split_rows,temporal_settings,temporal_metadata
from .metrics import BinaryMetrics


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2 ** 20), b''):
            h.update(block)
    return h.hexdigest()


def save_array(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.npy.tmp')
    with tmp.open('wb') as stream:
        np.save(stream, value, allow_pickle=False)
    tmp.replace(path)


def save_checkpoint(path, value):
    path = Path(path)
    tmp = path.with_suffix('.pt.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def masked_loss(logits, target):
    count = (target != 19).sum()
    loss = F.cross_entropy(logits.float(), target.long(), ignore_index=19, reduction='sum')
    return loss / count.clamp_min(1), int(count.item())


def make_model(source):
    spec = importlib.util.spec_from_file_location('campaign_hrnet', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HighResolutionNet(in_channels=10, n_classes=3, timestamps=1)


def export_prediction(output, pid, geographic_fold, timestamp, prediction, probabilities, provenance,source_dates=None):
    if geographic_fold not in provenance['folds']['test'] or any(geographic_fold in provenance['folds'][s] for s in ('train', 'val')):
        raise ValueError('Cannot export a patch used for training or checkpoint selection')
    output = Path(output)
    save_array(output / 'masks' / f'{pid}.npy', (prediction == 1).astype(np.uint8))
    save_array(output / 'classes' / f'{pid}.npy', prediction.astype(np.uint8))
    save_array(output / 'probabilities' / f'{pid}.npy', probabilities.astype(np.float32))
    save_json(output / 'metadata' / f'{pid}.json', {
        **provenance, 'patch_id': int(pid), 'geographic_fold': int(geographic_fold),
        **temporal_metadata(provenance.get('temporal_mode','first'),source_dates or [timestamp]),
        'classes': {'background': 0, 'crop': 1, 'margin': 2}, 'void': 19,
        'binary_rule': 'argmax of 3 classes == 1; margin -> background',
        'artifacts_sha256': {kind: digest(output / kind / f'{pid}.npy') for kind in ('masks', 'classes', 'probabilities')},
    })


def visual_panel(image, prediction, target, probabilities,temporal_mode='first'):
    rgb = np.asarray(image, dtype=np.float32)[[2, 1, 0]]
    low, high = np.percentile(rgb, [2, 98], axis=(1, 2), keepdims=True)
    rgb = (np.clip((rgb - low) / np.maximum(high - low, 1e-6), 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0)
    valid = target != 19
    palette = np.zeros((20, 3), dtype=np.uint8)
    palette[1], palette[2], palette[19] = [0, 200, 70], [255, 150, 0], [128, 128, 128]
    pr = palette[prediction].copy()
    pr[~valid] = 128
    pb = np.repeat(((prediction == 1) * 255).astype(np.uint8)[..., None], 3, axis=2)
    gt = np.repeat(((target == 1) * 255).astype(np.uint8)[..., None], 3, axis=2)
    heatmaps = []
    for index in (1, 2):
        prob = probabilities[index]
        heatmaps.append(np.stack([prob * 255, prob * 180, (1 - prob) * 255], axis=-1).astype(np.uint8))
    error = np.zeros_like(rgb)
    error[(prediction == 1) & (target != 1)] = [255, 0, 0]
    error[(prediction != 1) & (target == 1)] = [0, 80, 255]
    parts = [rgb, palette[target], pr, gt, pb, *heatmaps, error]
    for part in parts[1:]:
        part[~valid] = 128
    h, w = target.shape
    canvas = Image.new('RGB', (len(parts) * w, h + 24), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    labels = ['RGB median' if temporal_mode=='median' else 'RGB t=0', 'GT 3 classes', 'HRNet 3 classes', 'GT binary', 'Coarse binary', 'P(crop)', 'P(margin)', 'Errors FP/FN']
    for i, (label, part) in enumerate(zip(labels, parts)):
        canvas.paste(Image.fromarray(part), (i * w, 24))
        draw.text((i * w + 3, 5), label, fill='white')
    return np.asarray(canvas).transpose(2, 0, 1).copy()


def make_loader(dataset, settings, training, generator):
    kwargs = dict(batch_size=settings['batch_size'] if training else settings['eval_batch_size'],
                  shuffle=False, num_workers=settings['num_workers'], pin_memory=True,
                  generator=torch.Generator().manual_seed(settings.get('seed', 1)))
    if training:
        # Saved generator controls only ordering, independent of worker lifecycle.
        kwargs['sampler'] = RandomSampler(dataset, generator=generator)
    if settings['num_workers']:
        kwargs.update(prefetch_factor=2, persistent_workers=True)
    return DataLoader(dataset, **kwargs)


def run_epoch(model, batches, settings, optimizer=None, writer=None, epoch=0,
              global_step=0, batch_writer=None, visuals=(), export=None):
    training = optimizer is not None
    model.train(training)
    meter = BinaryMetrics()
    sums = dict(total=0., main=0., auxiliary=0.)
    valid_count = 0
    cm = np.zeros((3, 3), dtype=np.int64)
    start = time.monotonic()
    records = []
    for step, batch in enumerate(batches, 1):
        x = batch['image'].to('cuda', non_blocking=True)
        target = batch['target'].to('cuda', non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast('cuda', dtype=torch.bfloat16, enabled=settings['precision'] == 'bf16'):
            logits, aux_logits = model(x)
            main_loss, count = masked_loss(logits, target)
            aux_loss, _ = masked_loss(aux_logits, target)
            loss = main_loss + settings['auxiliary_weight'] * aux_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, step {step}')
        if training and count:
            loss.backward()
            optimizer.step()
        values = dict(total=float(loss.detach()), main=float(main_loss.detach()), auxiliary=float(aux_loss.detach()))
        for key, value in values.items():
            sums[key] += value * count
        valid_count += count
        predictions = logits.detach().argmax(1).cpu().numpy()
        probabilities = torch.softmax(logits.detach().float(), dim=1).cpu().numpy()
        truths = batch['target'].numpy()
        for i, (pred, truth, probs) in enumerate(zip(predictions, truths, probabilities)):
            meter.update(pred, truth, probs[1])
            valid = truth != 19
            cm += np.bincount((3 * truth[valid] + pred[valid]).ravel(), minlength=9).reshape(3, 3)
            pid, geo = int(batch['patch_id'][i]), int(batch['geographic_fold'][i])
            if writer and pid in visuals:
                # Visualization uses exactly the raw temporal representation fed to the model.
                row = next(r for r in batches.dataset.rows if r['patch_id'] == pid)
                raw, _ = batches.dataset.raw(row)
                writer.add_image(f'predictions/patch_{pid}', visual_panel(raw, pred, truth, probs,temporal_settings(settings)), epoch)
            if export:
                export_prediction(export['output'], pid, geo, batch['timestamp'][i], pred, probs, export['provenance'],source_dates=json.loads(batch['source_dates'][i]))
                patch_meter = BinaryMetrics()
                patch_meter.update(pred, truth, probs[1])
                records.append(dict(patch_id=pid, geographic_fold=geo, **patch_meter.compute()))
        if batch_writer:
            for key, value in values.items():
                batch_writer.add_scalar(f'loss/{key}', value, global_step + step)
        if step % settings['log_every'] == 0 or step == len(batches):
            elapsed = time.monotonic() - start
            print(f'epoch={epoch} phase={"train" if training else "eval"} batch={step}/{len(batches)} loss={values["total"]:.5f} elapsed={elapsed:.1f}s', flush=True)
    metrics = meter.compute()
    metrics.update(loss=sums['total'] / max(valid_count, 1), main_loss=sums['main'] / max(valid_count, 1),
                   auxiliary_loss=sums['auxiliary'] / max(valid_count, 1), seconds=time.monotonic() - start,
                   confusion_matrix_3class=cm.tolist())
    if writer:
        for key in ('iou', 'gtc', 'recall', 'precision', 'ap', 'ar'):
            if metrics[key] is not None:
                writer.add_scalar(f'metrics/{key}', metrics[key], epoch)
        for key in ('ap', 'ar'):
            if metrics[key] is not None:
                writer.add_scalar(f'objects/{key}50', metrics[key], epoch)
        for key in ('loss', 'main_loss', 'auxiliary_loss'):
            writer.add_scalar(f'loss/{key}', metrics[key], epoch)
        writer.add_scalar('timing/epoch_seconds', metrics['seconds'], epoch)
        writer.add_scalar('data/valid_pixels', metrics['valid_pixels'], epoch)
        for k, name in enumerate(('background', 'crop', 'margin')):
            union = cm[k].sum() + cm[:, k].sum() - cm[k, k]
            if union:
                writer.add_scalar(f'three_class_iou/{name}', cm[k, k] / union, epoch)
        writer.flush()
    return metrics, records


def datasets_for(campaign, settings, fold, limit=None):
    rows = json.loads((campaign / 'inputs' / 'manifest.json').read_text())['rows']
    splits = split_rows(rows, fold)
    train = splits['train']
    count = sum(row['pixels'] for row in train)
    mean = np.sum([row['sums'] for row in train], axis=0) / count
    variance = np.sum([row['squared_sums'] for row in train], axis=0) / count - mean ** 2
    std = np.sqrt(np.maximum(variance, 1e-12))
    mode=temporal_settings(settings)
    datasets = {split: PastisDataset(settings['dataset_root'], selected[:limit] if limit else selected, mean, std, campaign / 'inputs',temporal_mode=mode)
                for split, selected in splits.items()}
    manifest = dict(folds=FOLDS[fold], patch_ids={s: [r['patch_id'] for r in d.rows] for s, d in datasets.items()},
                    normalization=dict(source=f'training patches only; {"temporal median" if mode=="median" else "first timestamp"}; all pixels', mean=mean.tolist(), std=std.tolist()),
                    temporal_mode=mode,timestamp_index=None if mode=='median' else 0)
    return datasets, manifest


def setup(settings):
    torch.set_num_threads(settings['cpu_threads'])
    torch.manual_seed(settings['seed'])
    torch.cuda.manual_seed_all(settings['seed'])
    np.random.seed(settings['seed'])
    random.seed(settings['seed'])
    torch.backends.cudnn.benchmark = False


def train_fold(campaign, settings, fold):
    setup(settings)
    run = campaign / 'training' / f'fold_{fold}'
    run.mkdir(parents=True, exist_ok=True)
    datasets, manifest = datasets_for(campaign, settings, fold, settings.get('max_samples'))
    manifest_path = run / 'split_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Split or normalization changed on resume')
    save_json(manifest_path, manifest)
    config_path = run / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != settings:
        raise ValueError('Configuration changed on resume')
    save_json(config_path, settings)
    if (run / 'summary.json').exists():
        return
    model = make_model(campaign / 'code' / 'architecture.py').cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['learning_rate'])
    generator = torch.Generator().manual_seed(settings['seed'])
    first, best_score, best_epoch, global_step, history = 1, -1., 0, 0, []
    best = None
    latest = run / 'last_checkpoint.pt'
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=False)
        model.load_state_dict(state['state_dict'])
        optimizer.load_state_dict(state['optimizer'])
        first, best_score, best_epoch = state['epoch'] + 1, state['best_score'], state['best_epoch']
        global_step, history, best = state['global_step'], state['history'], state['best_checkpoint']
        random.setstate(state['rng']['python'])
        np.random.set_state(state['rng']['numpy'])
        torch.set_rng_state(state['rng']['torch'])
        torch.cuda.set_rng_state_all(state['rng']['cuda'])
        generator.set_state(state['rng']['loader'])
        save_checkpoint(run / 'best_checkpoint.pt', best)
        del state
    train_loader = make_loader(datasets['train'], settings, True, generator)
    val_loader = make_loader(datasets['val'], settings, False, torch.Generator().manual_seed(settings['seed']))
    tb = campaign / 'tensorboard' / f'fold_{fold}'
    writers = {s: SummaryWriter(str(tb / s), purge_step=first if first > 1 else None) for s in ('train', 'val')}
    batch_writer = SummaryWriter(str(tb / 'train_batches'), purge_step=global_step + 1 if first > 1 else None)
    visual_ids = {s: [r['patch_id'] for r in np.random.default_rng(settings['seed']).choice(d.rows, size=min(settings['tensorboard_images'], len(d)), replace=False)] for s, d in datasets.items()}
    save_json(run / 'visual_patch_ids.json', visual_ids)
    try:
        for epoch in range(first, settings['epochs'] + 1):
            print(f'FOLD {fold} EPOCH {epoch}/{settings["epochs"]}', flush=True)
            train, _ = run_epoch(model, train_loader, settings, optimizer, writers['train'], epoch, global_step, batch_writer, visual_ids['train'])
            global_step += len(train_loader)
            val, _ = run_epoch(model, val_loader, settings, writer=writers['val'], epoch=epoch, visuals=visual_ids['val'])
            if val['iou'] is None:
                raise ValueError('Validation has no valid pixels')
            improved = val['iou'] > best_score
            if improved:
                best_score, best_epoch = val['iou'], epoch
                best = dict(epoch=epoch, producer_fold=fold, settings=settings, state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, validation_iou=best_score)
            history.append(dict(epoch=epoch, train=train, val=val))
            rng = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(), loader=generator.get_state())
            state = dict(epoch=epoch, state_dict=model.state_dict(), optimizer=optimizer.state_dict(), best_score=best_score,
                         best_epoch=best_epoch, best_checkpoint=best, global_step=global_step, history=history, rng=rng)
            save_checkpoint(latest, state)
            if improved:
                save_checkpoint(run / 'best_checkpoint.pt', best)
            save_json(run / 'history.json', history)
            save_json(run / 'progress.json', dict(epoch=epoch, best_epoch=best_epoch, best_validation_iou=best_score,
                      train_seconds=train['seconds'], validation_seconds=val['seconds'], updated_at=time.time()))
            writers['train'].add_scalar('optimization/learning_rate', optimizer.param_groups[0]['lr'], epoch)
            writers['train'].add_scalar('gpu/peak_memory_gib', torch.cuda.max_memory_allocated() / 2 ** 30, epoch)
            print(f'fold={fold} epoch={epoch} train_iou={train["iou"]:.4f} val_iou={val["iou"]:.4f} best_epoch={best_epoch}', flush=True)
    finally:
        for writer in writers.values():
            writer.close()
        batch_writer.close()
    save_json(run / 'summary.json', dict(fold=fold, epochs=settings['epochs'], best_epoch=best_epoch, best_validation_iou=best_score))


def evaluate_fold(campaign, settings, fold):
    setup(settings)
    run = campaign / 'test' / f'fold_{fold}'
    run.mkdir(parents=True, exist_ok=True)
    if (run / 'metrics.json').exists():
        return
    checkpoint = campaign / 'training' / f'fold_{fold}' / 'best_checkpoint.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = make_model(campaign / 'code' / 'architecture.py').cuda()
    model.load_state_dict(state['state_dict'])
    datasets, manifest = datasets_for(campaign, settings, fold, settings.get('max_samples'))
    data = datasets['test']
    provenance = dict(producer_fold=fold, folds=FOLDS[fold], epoch=state['epoch'], checkpoint_sha256=digest(checkpoint),
                      temporal_mode=temporal_settings(settings),
                      normalization=manifest['normalization'], source_provenance_sha256=digest(campaign / 'source_provenance.json'))
    output = campaign / 'coarse' / 'official_out_of_fold'
    with SummaryWriter(str(campaign / 'tensorboard' / f'fold_{fold}' / 'test')) as writer:
        metrics, records = run_epoch(model, make_loader(data, settings, False, torch.Generator().manual_seed(settings['seed'])), settings,
                    writer=writer, epoch=state['epoch'], visuals=[r['patch_id'] for r in data.rows[:settings['tensorboard_images']]],
                    export=dict(output=output, provenance=provenance))
    if records:
        with (run / 'per_patch.csv').open('w', newline='') as stream:
            out = csv.DictWriter(stream, fieldnames=list(records[0]))
            out.writeheader()
            out.writerows(records)
    save_json(run / 'metrics.json', dict(fold=fold, best_epoch=state['epoch'], metrics=metrics, checkpoint_sha256=provenance['checkpoint_sha256']))
