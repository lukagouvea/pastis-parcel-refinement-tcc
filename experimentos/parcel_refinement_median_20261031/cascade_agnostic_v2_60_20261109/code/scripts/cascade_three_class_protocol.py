"""Authenticate the extra HRNet class mask through its existing OOF metadata."""
import hashlib
import json
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


def patch_provenance(cache,row,known,verify_arrays):
    cache=Path(cache);pid=row['patch_id'];prefix='coarse/official_out_of_fold'
    meta_name=f'{prefix}/metadata/{pid}.json';raw=(cache/meta_name).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=known[meta_name]:raise ValueError('OOF metadata changed')
    meta=json.loads(raw);folds=meta['folds']
    if row['fold'] not in folds['test'] or row['fold'] in folds['train']+folds['val']:
        raise ValueError('Coarse patch was not held out by HRNet')
    paths=(f'inputs/images/{pid}.npy',f'inputs/targets/{pid}.npy',f'{prefix}/masks/{pid}.npy',f'{prefix}/probabilities/{pid}.npy',meta_name)
    result={name:known[name] for name in paths}
    for kind in ('masks','probabilities'):
        if meta['artifacts_sha256'][kind]!=result[f'{prefix}/{kind}/{pid}.npy']:raise ValueError('OOF artifact manifest disagrees')
    result[f'{prefix}/classes/{pid}.npy']=meta['artifacts_sha256']['classes']
    if verify_arrays:
        for name,value in result.items():
            if digest(cache/name)!=value:raise ValueError('OOF input changed: '+name)
    return result
