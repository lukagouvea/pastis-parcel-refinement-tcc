"""Validation coarses from the fixed HRNet train123/val4/test5 checkpoint."""
import json
from pathlib import Path

import numpy as np
import torch

from parcel_hrnet.data import temporal_metadata
from parcel_hrnet.engine import digest, save_json, save_array


def read(path): return json.loads(Path(path).read_text())


def verify_hrnet_reference(root):
    reference = read(root/'validation_hrnet_reference.json')
    for key in ('checkpoint','architecture','manifest'):
        if digest(reference[key]) != reference[key+'_sha256']:
            raise ValueError('Fixed-split HRNet reference changed: '+key)
    manifest = read(reference['manifest'])
    if manifest['folds'] != dict(train=[1,2,3],val=[4],test=[5]):
        raise ValueError('HRNet must use train123/val4/test5')
    norm = manifest['normalization']
    mean, std = np.asarray(norm['mean'], np.float32), np.asarray(norm['std'], np.float32)
    if mean.shape != (10,) or std.shape != (10,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any():
        raise ValueError('Invalid fixed-split HRNet normalization')
    return reference, manifest


def verify_validation_cache(root):
    reference, _ = verify_hrnet_reference(root)
    proof = read(root/'validation_coarse_provenance.json')
    if (proof.get('valid') is not True or proof['checkpoint_sha256'] != reference['checkpoint_sha256']
            or proof['source_provenance_sha256'] != digest(root/'source_provenance.json')):
        raise ValueError('Validation coarses no longer match the frozen experiment')
    rows = read(root/'split_manifest.json')['val_full']
    expected = {row['patch_id'] for row in rows}
    if any(row['fold']!=4 for row in rows) or proof['patch_ids'] != sorted(expected):
        raise ValueError('Only complete fold4 validation may be exported')
    cache = Path(read(root/'config.json')['validation_coarse_run'])
    for kind, suffix in [('masks','.npy'),('probabilities','.npy'),('metadata','.json')]:
        if {int(p.stem) for p in (cache/'coarse/official_out_of_fold'/kind).glob('*'+suffix)} != expected:
            raise ValueError('Validation coarse coverage mismatch')
    for relative, sha in proof['files'].items():
        if digest(cache/relative) != sha: raise ValueError('Validation coarse changed: '+relative)
    return proof


def generate_validation_coarses(root):
    from parcel_hrnet.engine import make_model
    if (root/'validation_coarse_provenance.json').exists():
        verify_validation_cache(root)
        return
    reference, manifest = verify_hrnet_reference(root)
    settings = read(root/'config.json')
    rows = read(root/'split_manifest.json')['val_full']
    if not rows or any(row['fold']!=4 for row in rows): raise ValueError('Only fold4 may be inferred')
    device = torch.device(settings['training']['device'])
    torch.set_num_threads(settings['training']['cpu_threads'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    state = torch.load(reference['checkpoint'], map_location='cpu', weights_only=False)
    if state['producer_fold'] != 1 or state['epoch'] != reference['epoch']:
        raise ValueError('Unexpected fixed-split HRNet checkpoint')
    model = make_model(reference['architecture']).to(device)
    model.load_state_dict(state['state_dict'])
    model.eval()
    mean = np.asarray(manifest['normalization']['mean'], np.float32)[:,None,None]
    std = np.asarray(manifest['normalization']['std'], np.float32)[:,None,None]
    output = Path(settings['validation_coarse_run'])/'coarse/official_out_of_fold'
    original = Path(settings['coarse_run'])
    files = {}
    with torch.inference_mode():
        for offset in range(0, len(rows), 4):
            batch_rows = rows[offset:offset+4]
            images = [np.load(original/f'inputs/images/{row["patch_id"]}.npy', allow_pickle=False) for row in batch_rows]
            if any(image.ndim!=3 or image.shape[0]!=10 or not np.isfinite(image).all() for image in images):
                raise ValueError('Invalid validation median image')
            batch = torch.from_numpy(np.stack([(image-mean)/std for image in images])).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
                logits, _ = model(batch)
            probabilities = logits.float().softmax(1).cpu().numpy()
            predictions = logits.argmax(1).cpu().numpy()
            for row, prediction, probability in zip(batch_rows, predictions, probabilities):
                if not np.isfinite(probability).all() or not np.allclose(probability.sum(0),1.,atol=1e-5):
                    raise ValueError('Invalid fixed-split HRNet probabilities')
                pid = row['patch_id']
                save_array(output/f'masks/{pid}.npy', (prediction==1).astype(np.uint8))
                save_array(output/f'probabilities/{pid}.npy', probability)
                save_json(output/f'metadata/{pid}.json', dict(patch_id=pid, geographic_fold=4, usage='validation',
                          producer_fold=1, folds=manifest['folds'], checkpoint_sha256=reference['checkpoint_sha256'],
                          epoch=reference['epoch'], normalization=manifest['normalization'],
                          **temporal_metadata('median',row['dates'])))
                for kind, suffix in [('masks','.npy'),('probabilities','.npy'),('metadata','.json')]:
                    path = output/kind/f'{pid}{suffix}'
                    files[str(path.relative_to(Path(settings['validation_coarse_run'])))] = digest(path)
            if (offset+len(batch_rows))%64==0 or offset+len(batch_rows)==len(rows):
                print(f'HRNet train123 validation export: {offset+len(batch_rows)}/{len(rows)}', flush=True)
    save_json(root/'validation_coarse_provenance.json', dict(valid=True, patch_ids=sorted(row['patch_id'] for row in rows),
              checkpoint_sha256=reference['checkpoint_sha256'], source_provenance_sha256=digest(root/'source_provenance.json'),files=files))
    verify_validation_cache(root)
