"""Online synthetic coarses and an audited synthetic-to-OOF handoff."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage
import torch
from torch.utils.data import Dataset

from parcel_hrnet.engine import digest, save_json
from .data import crop_triplet


OPERATIONS = ('erode', 'dilate', 'shift', 'holes', 'blobs', 'resample', 'elastic')


def corrupt_mask(target, valid, rng, operation=None):
    """Perturb a binary GT in native pixels; invalid labels never enter geometry."""
    target = np.asarray(target, dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    if target.ndim != 2 or target.shape != valid.shape:
        raise ValueError('Matching 2D target and validity required')
    mask = (target & valid).copy()
    if not valid.any():
        return mask
    operation = operation or rng.choice(OPERATIONS)
    radius = int(rng.integers(1, 5))
    if operation == 'erode':
        mask = ndimage.binary_erosion(mask, iterations=radius)
    elif operation == 'dilate':
        mask = ndimage.binary_dilation(mask, iterations=radius)
    elif operation == 'shift':
        offset = rng.integers(-4, 5, size=2)
        if not offset.any():
            offset[0] = 1
        mask = ndimage.shift(mask.astype(np.uint8), offset, order=0, mode='constant', cval=0).astype(bool)
    elif operation in ('holes', 'blobs'):
        locations = np.argwhere((mask if operation == 'holes' else ~mask) & valid)
        yy, xx = np.indices(mask.shape)
        for _ in range(int(rng.integers(1, 5)) if len(locations) else 0):
            y, x = locations[int(rng.integers(len(locations)))]
            disk = (yy-y)**2 + (xx-x)**2 <= int(rng.integers(1, 9))**2
            mask[disk] = operation == 'blobs'
    elif operation == 'resample':
        # Average low-resolution coverage followed by nearest upsampling.
        # Random subpixel alignment avoids always preserving aligned rectangles.
        factor = int(rng.choice([2, 4, 8]))
        h, w = mask.shape
        offset = rng.integers(0, factor, size=2)
        shifted = ndimage.shift(mask.astype(float), offset, order=0, mode='constant')
        low = ndimage.uniform_filter(shifted, size=factor, mode='constant')[::factor, ::factor]
        expanded = np.repeat(np.repeat(low >= .5, factor, 0), factor, 1)[:h, :w]
        mask = ndimage.shift(expanded.astype(np.uint8), -offset, order=0, mode='constant').astype(bool)
    elif operation == 'elastic':
        yy, xx = np.indices(mask.shape, dtype=float)
        displacement = []
        for _ in range(2):
            field = ndimage.gaussian_filter(rng.standard_normal(mask.shape), sigma=4)
            field *= float(rng.uniform(1, 4)) / max(float(field.std()), 1e-6)
            displacement.append(field)
        mask = ndimage.map_coordinates(mask.astype(float), [yy+displacement[0], xx+displacement[1]], order=1, mode='constant') >= .5
    else:
        raise ValueError(f'Unknown corruption: {operation}')
    return mask & valid


def synthetic_sample(sample, seed, epoch, replica, identity_probability):
    """One deterministic corruption; shared by train and held-out synthetic bank."""
    pid=int(sample['metadata']['patch_id'])
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,pid,replica]))
    target=sample['target'].numpy();valid=sample['valid_mask'].numpy()
    operation='identity' if rng.random()<identity_probability else str(rng.choice(OPERATIONS))
    coarse=target&valid if operation=='identity' else corrupt_mask(target,valid,rng,operation)
    sample['coarse_mask']=torch.from_numpy(coarse.copy());sample['coarse_probability']=coarse.astype(np.float32)
    sample['metadata']={**sample['metadata'],'coarse_source':'synthetic','synthetic_epoch':epoch,
                        'synthetic_replica':replica,'synthetic_operation':operation}
    return sample


class SyntheticCoarseDataset(Dataset):
    """Multiple fresh synthetic coarses per training patch, keyed by epoch."""

    def __init__(self, base, repeats=8, seed=42, identity_probability=.1):
        if type(repeats) is not int or repeats < 1:
            raise ValueError('Positive integer synthetic repeats required')
        if not np.isfinite(identity_probability) or not 0 <= identity_probability <= 1:
            raise ValueError('Identity probability must be in [0,1]')
        if not base.rows or any(row['fold'] not in (1, 2, 3) for row in base.rows):
            raise ValueError('Synthetic training is restricted to geographic folds 1–3')
        self.base = base
        self.repeats = repeats
        self.seed = seed
        self.identity_probability = identity_probability
        self.epoch = 0

    def __len__(self):
        return len(self.base) * self.repeats

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def native(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        patch_index, replica = divmod(index, self.repeats)
        return synthetic_sample(self.base.native(patch_index),self.seed,self.epoch,replica,self.identity_probability)

    def __getitem__(self, index):
        return crop_triplet(self.native(index), self.base.model_size, self.base.pad_width, self.base.augment)


def stage_configs(root, settings):
    """Resolve independent optimizers/runs connected only by selected weights."""
    from .training import validate_config

    root = Path(root)
    for key in ('synthetic_epochs', 'synthetic_repeats', 'finetune_epochs'):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    base = settings['base_config']
    if base['splits'] != dict(train=[1, 2, 3], val=[4], test=[5]):
        raise ValueError('Curriculum requires train folds 1–3, validation fold 4, test fold 5')
    if base.get('image_channels', 3) != 3:
        raise ValueError('This curriculum uses the RGB checkpoint protocol')
    synthetic = {**base, 'epochs':settings['synthetic_epochs'], 'training_source':'synthetic',
                 'synthetic_repeats':settings['synthetic_repeats'],
                 'synthetic_identity_probability':settings['synthetic_identity_probability']}
    finetune = {**base, 'epochs':settings['finetune_epochs'], 'training_source':'oof',
                'initial_checkpoint':str(root / 'synthetic/best_model.pth')}
    for config in (synthetic, finetune):
        validate_config(config)
    return synthetic, finetune


def prepare_handoff(root, settings):
    """Record the selected checkpoint once; reject changes on retry/resume."""
    root = Path(root)
    _, config = stage_configs(root, settings)
    source = root / 'synthetic'
    if not (source / 'training_summary.json').is_file():
        raise ValueError('Synthetic training/checkpoint selection must finish before handoff')
    checkpoint = Path(config['initial_checkpoint'])
    summary = json.loads((source / 'training_summary.json').read_text())
    provenance = dict(initial_checkpoint=str(checkpoint), initial_checkpoint_sha256=digest(checkpoint),
                      selected_epoch=summary['best_epoch'], selection_source='real_oof_validation_fold_4',
                      training_summary_sha256=digest(source / 'training_summary.json'), optimizer_transferred=False)
    path = root / 'handoff.json'
    if path.exists() and json.loads(path.read_text()) != provenance:
        raise ValueError('Selected synthetic checkpoint or summary changed after handoff')
    save_json(path, provenance)
    save_json(root / 'oof_config.json', config)
    return provenance
