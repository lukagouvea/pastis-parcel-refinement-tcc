"""Producer-free CascadePSP v2 data, training and completion audits."""
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.tensorboard import SummaryWriter

from parcel_hrnet.engine import digest, save_json, save_checkpoint
from parcel_segrefiner.agnostic import geometry_score
from parcel_segrefiner.epoch_logging import NullBatchWriter
from parcel_segrefiner.legacy_state import capture_rng, restore_rng
from parcel_segrefiner.synthetic_v2_data import _sample, verify_bank, validate_settings
from .data import CascadeDataset
from .engine import evaluate, train_epoch, seed
from .losses import CascadeLoss
from .model import build_model
from .folds import fold_spec


def read(path):
    return json.loads(Path(path).read_text())


def validate_splits(splits,split_id=1):
    groups = {}
    for key, folds in fold_spec(split_id).items():
        rows = splits[key]
        ids = {r['patch_id'] for r in rows}
        if not rows or len(ids) != len(rows) or any(r['fold'] not in folds for r in rows):
            raise ValueError('Invalid geographic split: '+key)
        groups[key] = ids
    if any(groups[a] & groups[b] for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]):
        raise ValueError('Geographic splits overlap')


class SyntheticCascadeDataset(CascadeDataset):
    def __init__(self, cache, rows, seed=42, augment=True,train_folds=(1,2,3)):
        if not rows or any(r['fold'] not in train_folds for r in rows):
            raise ValueError('Only producer-free geographic folds1–3 may train')
        super().__init__(cache, rows, '10bands', augment=augment, seed=seed, load_coarse=False)

    def __len__(self):
        return len(self.rows)*4

    def native(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        patch, replica = divmod(index, 4)
        return _sample(super().native(patch), self.seed, self.epoch, replica, 'train')


class FixedSyntheticCascade(CascadeDataset):
    def __init__(self, root, domain='primary'):
        root = Path(root)
        verify_bank(root, domain)
        c = read(root/'config.json')['base_config']
        rows = read(root/'split_manifest.json')['val']
        self.validation_fold=fold_spec(c.get('split_id',1))['val'][0]
        if not rows or any(r['fold'] != self.validation_fold for r in rows):
            raise ValueError('Only geographic fold4 may validate')
        super().__init__(c['coarse_run'], rows, '10bands', load_coarse=False)
        self.bank = root/('validation_bank' if domain == 'primary' else 'stress_bank')
        self.domain = domain

    def set_epoch(self, epoch):
        if epoch != 0:
            raise ValueError('Synthetic validation bank must remain fixed')

    def native(self, index):
        sample = super().native(index)
        pid = sample['metadata']['patch_id']
        mask = np.load(self.bank/f'masks/{pid}.npy', allow_pickle=False)
        meta = read(self.bank/f'metadata/{pid}.json')
        if (meta.get('patch_id') != pid or meta.get('geographic_fold') != self.validation_fold
                or meta.get('synthetic_epoch') != 0 or meta.get('coarse_source') != 'synthetic'
                or meta.get('synthetic_v2', {}).get('domain') != self.domain
                or mask.shape != sample['target'].shape or not np.isin(mask, [0, 1]).all()
                or mask[~sample['valid_mask'].numpy()].any()):
            raise ValueError('Invalid fixed synthetic corruption')
        sample.update(coarse_mask=torch.from_numpy(mask.astype(bool)), coarse_probability=mask.astype(np.float32))
        sample['metadata'] = {**sample['metadata'], **meta}
        return sample


def verify_campaign(root):
    root = Path(root)
    settings = read(root/'config.json')
    c = settings['base_config']
    proof = read(root/'source_provenance.json')
    validate_settings(c)
    splits = read(root/'split_manifest.json')
    validate_splits(splits,c.get('split_id',1))
    if (settings['selection_metric'] != 'mean_iou_boundary_iou' or c['image_channels'] != 10
            or c['early_stopping'] or type(c['epochs']) is not int or c['epochs'] < 1
            or c.get('loss','bce') not in ('bce','bce_edge')):
        raise ValueError('Fixed-epoch ten-band synthetic geometric selection required')
    for relative, sha in proof['files'].items():
        if digest(root/relative) != sha:
            raise ValueError('Frozen campaign changed: '+relative)
    if digest(c['initial_checkpoint']) != proof['initial_checkpoint_sha256']:
        raise ValueError('Original Cascade weights changed')
    if 'cached_image_manifest_sha256' in proof:
        if digest(Path(c['coarse_run'])/'inputs/manifest.json') != proof['cached_image_manifest_sha256']:
            raise ValueError('Shared median input manifest changed')
    expected = {f'inputs/{kind}/{r["patch_id"]}.npy' for r in splits['train']+splits['val']
                for kind in ('images', 'targets')}
    inputs = read(root/'input_provenance.json')
    if set(inputs['files']) != expected or inputs.get('producer_predictions_accessed') is not False:
        raise ValueError('Only complete training/validation images and targets may enter provenance')
    for relative, sha in inputs['files'].items():
        if digest(Path(c['coarse_run'])/relative) != sha:
            raise ValueError('Training image/target changed: '+relative)
    for domain in ('primary', 'stress'):
        verify_bank(root, domain)
    return settings


def setup(c):
    torch.set_num_threads(c['cpu_threads'])
    seed(c['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def verify_training(root):
    root = Path(root)
    if not (root/'training/completion.json').exists():
        raise ValueError('Completed synthetic training required before test')
    settings = verify_campaign(root)
    run = root/'training'
    proof = read(run/'completion.json')
    if proof['source_provenance_sha256'] != digest(root/'source_provenance.json'):
        raise ValueError('Training source changed')
    for relative, sha in proof['files'].items():
        if digest(run/relative) != sha:
            raise ValueError('Training artifact changed: '+relative)
    result = read(run/'summary.json')
    history = read(run/'history.json')
    if (result['completed_epoch'] != settings['base_config']['epochs']
            or result.get('loss','bce') != settings['base_config'].get('loss','bce')
            or result['best_checkpoint_sha256'] != digest(run/'best_model.pth')
            or result['selection_metric'] != 'mean_iou_boundary_iou'
            or result['test_evaluated'] is not False or result['stress_used_for_selection'] is not False
            or read(run/'config.json') != settings['base_config']
            or [h['epoch'] for h in history] != list(range(result['completed_epoch']+1))):
        raise ValueError('Training identity/completion mismatch')
    best_score = history[0]['score']
    best_epoch = 0
    for row in history[1:]:
        if row['score'] > best_score+settings['base_config']['min_delta']:
            best_score, best_epoch = row['score'], row['epoch']
    if (best_epoch != result['best_epoch']
            or not np.isclose(best_score, result['selection_score'], rtol=0, atol=1e-12)):
        raise ValueError('Weights were not selected by synthetic validation history')
    return result


def train(root):
    root = Path(root)
    settings = verify_campaign(root)
    if (root/'training/completion.json').exists():
        return verify_training(root)
    c = settings['base_config']
    run = root/'training'
    run.mkdir(exist_ok=True)
    if (run/'config.json').exists() and read(run/'config.json') != c:
        raise ValueError('Training configuration changed')
    save_json(run/'config.json', c)
    setup(c)
    device = torch.device(c['device'])
    model = build_model(c['initial_checkpoint'], '10bands', device)
    seed(c['seed'])
    loss = CascadeLoss(c.get('loss','bce')).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=c['learning_rate'], weight_decay=c['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=2, min_lr=1e-7)
    scaler = torch.amp.GradScaler('cuda', enabled=c['amp'] and device.type == 'cuda', init_scale=1024.)
    generator = torch.Generator().manual_seed(c['seed'])
    data = SyntheticCascadeDataset(c['coarse_run'], read(root/'split_manifest.json')['train'], c['seed'],train_folds=fold_spec(c.get('split_id',1))['train'])
    validation = FixedSyntheticCascade(root)
    loader = DataLoader(data, batch_size=c['batch_size'], sampler=RandomSampler(data, generator=generator),
                        num_workers=0, pin_memory=device.type == 'cuda', generator=torch.Generator().manual_seed(c['seed']))
    latest = run/'last_checkpoint.pt'
    first, step, best_epoch, best_score = 1, 0, 0, -float('inf')
    history, best_state = [], None
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=False)
        if (state['config_sha256'] != digest(run/'config.json')
                or state['source_provenance_sha256'] != digest(root/'source_provenance.json')):
            raise ValueError('Resume state no longer matches frozen source/config')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        restore_rng(state['rng'], generator)
        first, step, history = state['epoch']+1, state['step'], state['history']
        best_epoch, best_score, best_state = state['best_epoch'], state['best_score'], state['best_state']
        del state
        save_checkpoint(run/'best_model.pth', best_state)
    def snapshot(epoch):
        save_checkpoint(latest, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(), rng=capture_rng(generator), epoch=epoch, step=step, history=history,
            best_epoch=best_epoch, best_score=best_score, best_state=best_state,
            config_sha256=digest(run/'config.json'), source_provenance_sha256=digest(root/'source_provenance.json')))
        save_json(run/'history.json', history)
    started = time.monotonic()
    with SummaryWriter(str(root/'tensorboard/validation'), purge_step=first if latest.exists() else None) as val_writer, \
            SummaryWriter(str(root/'tensorboard/optimization'), purge_step=first if latest.exists() else None) as writer:
        if not latest.exists():
            metrics = evaluate(model, validation, loss, c, val_writer, 0)
            best_score = geometry_score(metrics)
            scheduler.step(best_score)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            save_checkpoint(run/'best_model.pth', best_state)
            history.append(dict(epoch=0, score=best_score, validation=metrics, best_epoch=0))
            snapshot(0)
        for epoch in range(first, c['epochs']+1):
            print(f'CASCADE SYNTHETIC V2 epoch={epoch}/{c["epochs"]} samples={len(data)}', flush=True)
            optimization, step = train_epoch(model, loader, optimizer, scaler, loss, c, NullBatchWriter(), step)
            metrics = evaluate(model, validation, loss, c, val_writer, epoch)
            value = geometry_score(metrics)
            improved = value > best_score+c['min_delta']
            if improved:
                best_epoch, best_score = epoch, value
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            scheduler.step(value)
            writer.add_scalar('loss/online_epoch_mean', optimization['loss_components']['loss'], epoch)
            writer.add_scalar('optimizer/learning_rate', optimizer.param_groups[0]['lr'], epoch)
            writer.add_scalar('optimizer/skipped_steps', optimization['skipped_steps'], epoch)
            val_writer.add_scalar('selection/mean_iou_boundary_iou', value, epoch)
            history.append(dict(epoch=epoch, optimization=optimization, validation=metrics, score=value,
                                best_epoch=best_epoch, best_score=best_score, learning_rate=optimizer.param_groups[0]['lr']))
            snapshot(epoch)
            if improved:
                save_checkpoint(run/'best_model.pth', best_state)
            save_json(run/'progress.json', dict(phase='training', epoch=epoch, best_epoch=best_epoch,
                      score=value, training_seconds=optimization['seconds'], validation_seconds=metrics['seconds'], updated_at=time.time()))
            print(f'EPOCH RESULT epoch={epoch} score={value:.6f} best_epoch={best_epoch} best_score={best_score:.6f}', flush=True)
        save_checkpoint(run/'last_model.pth', {k: v.detach().cpu() for k, v in model.state_dict().items()})
        model.load_state_dict(best_state)
        final = evaluate(model, validation, loss, c, output=run/'validation_best', epoch=best_epoch)
        stress = evaluate(model, FixedSyntheticCascade(root, 'stress'), loss, c, output=run/'validation_stress', epoch=best_epoch)
    if not math.isclose(geometry_score(final), best_score, rel_tol=0, abs_tol=1e-12):
        raise ValueError('Selected checkpoint confirmation differs from synthetic selection')
    result = dict(status='completed', loss=c.get('loss','bce'), completed_epoch=history[-1]['epoch'], best_epoch=best_epoch,
        selection_metric='mean_iou_boundary_iou', selection_score=geometry_score(final),
        synthetic_validation=final, stress_validation=stress, stress_used_for_selection=False,
        best_checkpoint_sha256=digest(run/'best_model.pth'), last_checkpoint_sha256=digest(run/'last_model.pth'),
        training_samples_per_epoch=len(data), train_patches=len(data.rows), validation_patches=len(validation),
        attempted_batches=step, optimizer_updates=sum(h.get('optimization', {}).get('updates', 0) for h in history),
        skipped_optimizer_steps=sum(h.get('optimization', {}).get('skipped_steps', 0) for h in history),
        seconds_this_execution=time.monotonic()-started, test_evaluated=False)
    save_json(run/'summary.json', result)
    files = {str(p.relative_to(run)): digest(p) for folder in ('validation_best', 'validation_stress')
             for p in (run/folder).rglob('*') if p.is_file()}
    for name in ('summary.json', 'config.json', 'history.json', 'best_model.pth', 'last_model.pth', 'last_checkpoint.pt'):
        files[name] = digest(run/name)
    save_json(run/'completion.json', dict(files=files, source_provenance_sha256=digest(root/'source_provenance.json')))
    save_json(run/'progress.json', dict(phase='trained', epoch=result['completed_epoch'], best_epoch=best_epoch, updated_at=time.time()))
    return result
