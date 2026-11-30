"""Identity checks for the frozen dual-producer Cascade experiment."""
from pathlib import Path

from parcel_hrnet.engine import digest
from parcel_cascade.agnostic import validate_splits
from .campaign import read,input_paths,seal_outputs,verify_seal
from .producers import PRODUCERS,producer_for


def verify_inputs(root,test=False):
    c=read(root/'config.json');splits=read(root/'split_manifest.json')
    rows=splits['test'] if test else splits['train']+splits['val']
    proof=read(root/('test_input_provenance.json' if test else 'input_provenance.json'))['producers']
    if set(proof)!=set(PRODUCERS):raise ValueError('Both producer input proofs required')
    for producer in PRODUCERS:
        if set(proof[producer])!=input_paths(rows):raise ValueError('Input coverage differs from declared split')
        for rel,sha in proof[producer].items():
            if digest(Path(c['producers'][producer])/rel)!=sha:raise ValueError('Producer input changed: '+producer+'/'+rel)
    for row in rows:
        for kind in ['images','targets']:
            rel=f'inputs/{kind}/{row["patch_id"]}.npy'
            if proof['hrnet'][rel]!=proof['unet2d'][rel]:raise ValueError('Producer image/target identity mismatch')


def verify_campaign(root):
    root=Path(root);c=read(root/'config.json');proof=read(root/'source_provenance.json');training=c['training']
    if (set(c['producers'])!=set(PRODUCERS) or training['producers']!=c['producers']
            or c.get('existing_oof_authorized') is not True or c.get('indirect_test_fold_dependency') is not True
            or c.get('independent_outer_test') is not False or c['selection_metric']!='mean_geometry_both_producers'
            or type(training.get('real_only',False)) is not bool
            or c['mixture_ratio']!=(dict(real=1.,synthetic_strong=0.) if training.get('real_only',False) else dict(real=.8,synthetic_strong=.2))
            or training['image_channels']!=10 or training['temporal_mode']!='median'
            or training.get('loss','bce') not in ('bce','gdl','bce_edge')):
        raise ValueError('Frozen Cascade dual-producer mixture protocol required')
    validate_splits(read(root/'split_manifest.json'),training.get('split_id',1))
    for rel,sha in proof['files'].items():
        if digest(root/rel)!=sha:raise ValueError('Frozen source changed: '+rel)
    if digest(training['initial_checkpoint'])!=proof['initial_sha256']:
        raise ValueError('Initial checkpoint changed')
    initialization=training.get('initialization','synthetic')
    if initialization=='upstream':
        if training.get('warm_start') is not None or proof.get('warm_sha256') is not None:
            raise ValueError('Upstream initialization must not include synthetic weights')
    elif initialization=='synthetic':
        if not training.get('warm_start') or digest(training['warm_start'])!=proof['warm_sha256']:
            raise ValueError('Synthetic warm-start checkpoint changed')
    else:
        raise ValueError('Unknown initialization')
    verify_inputs(root)
    return c


def audit_metadata(producer,row,meta,source_sha,checkpoints,test_fold=5):
    from .campaign import audit_oof_metadata
    if producer not in PRODUCERS or (producer=='unet2d' and meta.get('model')!='unet2d'):
        raise ValueError('Incorrect producer metadata')
    if producer=='hrnet' and meta.get('model','hrnet')!='hrnet':raise ValueError('Incorrect HRNet metadata')
    # HRNet predates the explicit model field; all other OOF checks are identical.
    legacy=audit_oof_metadata(row,{**meta,'model':'unet2d'},source_sha,checkpoints)
    if test_fold==5:return legacy
    return dict(outer_test_in_producer_train=test_fold in meta['folds']['train'],outer_test_in_producer_validation=test_fold in meta['folds']['val'])


def verify_source_audit(audit,rows,seed,epoch,real_only=False):
    expected={(r['patch_id'],slot) for r in rows for slot in range(5)}
    records=audit['records'];keys=[(r['patch_id'],r['slot']) for r in records]
    if len(keys)!=len(expected) or set(keys)!=expected:raise ValueError('Incomplete actual source coverage')
    counts={key:0 for key in ['hrnet_oof','unet2d_oof','synthetic_strong']}
    for r in records:
        expected_source=producer_for(seed,epoch,r['patch_id'],r['slot'],slots=5 if real_only else 4)+'_oof' if r['slot']<4 or real_only else 'synthetic_strong'
        if r['epoch']!=epoch or r['source']!=expected_source:raise ValueError('Consumed source schedule differs')
        counts[r['source']]+=1
    synthetic=audit['synthetic_records'];ids=set() if real_only else {r['patch_id'] for r in rows}
    if (counts!=audit['counts'] or len(synthetic)!=len(ids) or {r['patch_id'] for r in synthetic}!=ids
            or any(r['epoch']!=epoch or r['seed']!=seed or r['generator']!='aggressive_compositions_v1' for r in synthetic)):
        raise ValueError('Source counts/synthetic epoch audit mismatch')

