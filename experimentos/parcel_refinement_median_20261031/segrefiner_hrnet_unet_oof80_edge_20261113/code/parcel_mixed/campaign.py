"""Frozen campaign and explicit authorization/provenance for existing OOF reuse."""
import json
from pathlib import Path

from parcel_hrnet.engine import digest,save_json
from parcel_cascade.agnostic import validate_splits


def read(path):return json.loads(Path(path).read_text())


def seal_outputs(run,root,extras=(),folders=()):
    files={name:digest(run/name) for name in extras}
    for folder in folders:
        files.update({str(p.relative_to(run)):digest(p) for p in (run/folder).rglob('*') if p.is_file()})
    save_json(run/'completion.json',dict(files=files,source_sha256=digest(root/'source_provenance.json')))


def verify_seal(run,root):
    proof=read(run/'completion.json')
    if proof['source_sha256']!=digest(root/'source_provenance.json'):raise ValueError('Output source changed')
    for name,sha in proof['files'].items():
        if digest(run/name)!=sha:raise ValueError('Output artifact changed: '+name)


def input_paths(rows):
    return {rel for row in rows for rel in [
        f'inputs/images/{row["patch_id"]}.npy',f'inputs/targets/{row["patch_id"]}.npy',
        *[f'coarse/official_out_of_fold/{kind}/{row["patch_id"]}.{ext}'
          for kind,ext in [('masks','npy'),('classes','npy'),('probabilities','npy'),('metadata','json')]]]}


def verify_campaign(root):
    root=Path(root);c=read(root/'config.json');proof=read(root/'source_provenance.json')
    if (c.get('existing_oof_authorized') is not True or c.get('indirect_test_fold_dependency') is not True
            or c['selection_metric']!='mean_iou_boundary_iou' or set(c['models'])!={'cascade','segrefiner'}):
        raise ValueError('Explicit existing-OOF provenance and paired model protocol required')
    splits=read(root/'split_manifest.json');validate_splits(splits)
    for name,sha in proof['files'].items():
        if digest(root/name)!=sha:raise ValueError('Frozen mixed source changed: '+name)
    for name,model in c['models'].items():
        p=proof['checkpoints'][name]
        if digest(model['initial_checkpoint'])!=p['initial_sha256'] or digest(model['warm_start'])!=p['warm_sha256']:
            raise ValueError('Initialization/warm-start checkpoint changed')
    files=read(root/'input_provenance.json')['files'];cache=Path(c['coarse_run'])
    if set(files)!=input_paths(splits['train']+splits['val']):raise ValueError('Unexpected non-training/validation inputs')
    for name,sha in files.items():
        if digest(cache/name)!=sha:raise ValueError('OOF training/validation input changed: '+name)
    return c


def verify_test_inputs(root):
    c=read(root/'config.json');rows=read(root/'split_manifest.json')['test']
    files=read(root/'test_input_provenance.json')['files']
    if set(files)!=input_paths(rows):raise ValueError('Only exact fold5 inputs allowed')
    for name,sha in files.items():
        if digest(Path(c['coarse_run'])/name)!=sha:raise ValueError('Final test input changed: '+name)


def audit_oof_metadata(row,meta,source_sha,checkpoints):
    from parcel_hrnet.data import FOLDS
    folds=meta['folds'];geo=row['fold'];producer=meta['producer_fold']
    if (meta.get('model')!='unet2d' or meta['patch_id']!=row['patch_id'] or meta['geographic_fold']!=geo
            or folds!=FOLDS[producer] or geo not in folds['test'] or geo in folds['train'] or geo in folds['val']
            or meta['source_provenance_sha256']!=source_sha or meta['checkpoint_sha256']!=checkpoints[producer]
            or meta.get('temporal_mode')!='median'):
        raise ValueError('Original U-Net2D OOF provenance required')
    # Exposure to outer fold5 is allowed ONLY because the user explicitly chose existing OOF reuse.
    return dict(test5_in_producer_train=5 in folds['train'],test5_in_producer_validation=5 in folds['val'])
