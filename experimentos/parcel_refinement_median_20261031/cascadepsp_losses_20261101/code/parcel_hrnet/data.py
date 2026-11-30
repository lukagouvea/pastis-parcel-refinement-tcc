import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .targets import make_target


FOLDS = {
    1: dict(train=[1, 2, 3], val=[4], test=[5]),
    2: dict(train=[2, 3, 4], val=[5], test=[1]),
    3: dict(train=[3, 4, 5], val=[1], test=[2]),
    4: dict(train=[4, 5, 1], val=[2], test=[3]),
    5: dict(train=[5, 1, 2], val=[3], test=[4]),
}


def temporal_settings(config):
    mode=config.get('temporal_mode','first')
    if mode not in ('first','median'):
        raise ValueError('temporal_mode must be first or median')
    index=config.get('timestamp_index',0 if mode=='first' else None)
    if index!=(0 if mode=='first' else None):
        raise ValueError('First uses timestamp_index=0; median uses null')
    return mode


def temporal_metadata(mode,dates):
    temporal_settings({'temporal_mode':mode})
    if not dates:raise ValueError('No acquisition dates')
    return dict(temporal_mode=mode,timestamp_index=0 if mode=='first' else None,
                timestamp=str(dates[0]) if mode=='first' else 'median',
                timestamp_count=1 if mode=='first' else len(dates),source_dates=list(dates))


def select_temporal_image(series,mode):
    temporal_settings({'temporal_mode':mode})
    if series.ndim!=4 or series.shape[1]!=10 or not len(series):
        raise ValueError('Expected nonempty Sentinel-2 series [T,10,H,W]')
    values=np.asarray(series if mode=='median' else series[0],dtype=np.float32)
    if not np.isfinite(values).all():raise ValueError('Nonfinite temporal image values')
    return np.median(values,axis=0).astype(np.float32) if mode=='median' else values


def load_rows(root):
    root = Path(root)
    features = json.loads((root / 'metadata.geojson').read_text())['features']
    rows, missing = [], []
    for feature in features:
        p = feature['properties']
        pid = int(p['ID_PATCH'])
        paths = [root / 'DATA_S2' / f'S2_{pid}.npy', root / 'ANNOTATIONS' / f'TARGET_{pid}.npy', root / 'INSTANCE_ANNOTATIONS' / f'INSTANCES_{pid}.npy']
        if not all(path.is_file() for path in paths):
            missing.append(pid)
            continue
        dates = p['dates-S2']
        rows.append(dict(patch_id=pid, fold=int(p['Fold']), dates=[dates[str(i)] for i in range(len(dates))]))
    rows.sort(key=lambda row: row['patch_id'])
    if len({r['patch_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate patch IDs')
    return rows, sorted(missing)


def split_rows(rows, fold):
    splits = {s: [r for r in rows if r['fold'] in folds] for s, folds in FOLDS[int(fold)].items()}
    ids = {s: {r['patch_id'] for r in values} for s, values in splits.items()}
    if any(ids[a] & ids[b] for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]):
        raise ValueError('Split overlap')
    return splits


class PastisDataset(Dataset):
    def __init__(self, root, rows, mean, std, cache=None,temporal_mode='first'):
        self.root, self.rows = Path(root), rows
        self.mean = np.asarray(mean, dtype=np.float32)[:, None, None]
        self.std = np.asarray(std, dtype=np.float32)[:, None, None]
        self.cache = Path(cache) if cache else None
        self.temporal_mode=temporal_settings({'temporal_mode':temporal_mode})
        if self.cache and (self.cache/'manifest.json').exists():
            mode=json.loads((self.cache/'manifest.json').read_text()).get('temporal_mode','first')
            if mode!=temporal_mode:raise ValueError('Temporal cache does not match requested representation')

    def __len__(self):
        return len(self.rows)

    def raw(self, row):
        pid = row['patch_id']
        if self.cache:
            image = np.load(self.cache / 'images' / f'{pid}.npy')
            target = np.load(self.cache / 'targets' / f'{pid}.npy')
        else:
            series = np.load(self.root / 'DATA_S2' / f'S2_{pid}.npy', mmap_mode='r')
            if series.ndim != 4 or len(series) != len(row['dates']):
                raise ValueError(f'Invalid temporal shape for patch {pid}')
            image = select_temporal_image(series,self.temporal_mode)
            semantic = np.load(self.root / 'ANNOTATIONS' / f'TARGET_{pid}.npy')[0]
            instances = np.load(self.root / 'INSTANCE_ANNOTATIONS' / f'INSTANCES_{pid}.npy')
            target = make_target(semantic, instances)
        if image.shape[0] != 10 or image.shape[1:] != target.shape or not np.isfinite(image).all():
            raise ValueError(f'Invalid image or alignment for patch {pid}')
        return image, target

    def __getitem__(self, index):
        row = self.rows[index]
        image, target = self.raw(row)
        return dict(image=torch.from_numpy(((image - self.mean) / self.std).copy()),
                    target=torch.from_numpy(target.astype(np.int64)),
                    patch_id=row['patch_id'], geographic_fold=row['fold'],
                    timestamp=temporal_metadata(self.temporal_mode,row['dates'])['timestamp'],
                    source_dates=json.dumps(row['dates']))
