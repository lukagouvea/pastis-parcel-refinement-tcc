"""Producer-free online dataset and sealed fixed banks for synthetic v2."""
from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from parcel_hrnet.engine import digest,save_array,save_json
from .data import SegRefinerDataset,crop_triplet
from .synthetic_v2 import VERSION,generate_mask,policy


def _read(path):return json.loads(Path(path).read_text())


def validate_settings(c):
    version=c.get('synthetic_generator','legacy')
    if version not in ('legacy',VERSION):raise ValueError('Unknown synthetic generator')
    if version==VERSION:
        if c.get('synthetic_policy')!=policy():raise ValueError('Synthetic v2 policy changed')
        if c.get('synthetic_repeats')!=4 or c.get('synthetic_identity_probability')!=.05:
            raise ValueError('Synthetic v2 requires four stratified replicas and5% identity')
    return version


def _sample(sample,seed,epoch,replica,domain):
    pid=int(sample['metadata']['patch_id'])
    mask,meta=generate_mask(sample['target'].numpy(),sample['valid_mask'].numpy(),seed,epoch,pid,replica,domain)
    sample['coarse_mask']=torch.from_numpy(mask.copy());sample['coarse_probability']=mask.astype(np.float32)
    sample['metadata']={**sample['metadata'],'coarse_source':'synthetic','synthetic_generator':VERSION,
        'synthetic_epoch':epoch,'synthetic_replica':replica,'synthetic_operation':'+'.join(meta['recipe']) or 'identity',
        'synthetic_v2':meta}
    return sample


class SyntheticV2Dataset(Dataset):
    def __init__(self,base,seed=42,train_folds=(1,2,3)):
        if base.load_coarse or not base.rows or any(r['fold'] not in train_folds for r in base.rows):
            raise ValueError('Prediction-free geographic folds1–3 required for synthetic v2 training')
        self.base=base;self.seed=seed;self.epoch=0
    def __len__(self):return len(self.base)*4
    def set_epoch(self,epoch):
        if type(epoch) is not int or epoch<0:raise ValueError('Nonnegative integer epoch required')
        self.epoch=epoch
    def native(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        patch,replica=divmod(index,4)
        return _sample(self.base.native(patch),self.seed,self.epoch,replica,'train')
    def __getitem__(self,index):
        return crop_triplet(self.native(index),self.base.model_size,self.base.pad_width,self.base.augment)


def _base(root):
    c=_read(root/'config.json')['base_config'];rows=_read(root/'split_manifest.json')['val']
    from parcel_cascade.folds import fold_spec
    val_fold=fold_spec(c.get('split_id',1))['val'][0]
    if not rows or any(r['fold']!=val_fold for r in rows):raise ValueError('Only declared geographic fold may validate')
    if len({r['patch_id'] for r in rows})!=len(rows):raise ValueError('Duplicate validation patches')
    return SegRefinerDataset(c['coarse_run'],rows,False,c['model_size'],c['pad_width'],
                            temporal_mode=c.get('temporal_mode'),image_channels=c['image_channels'],load_coarse=False)


def _bank_settings(root,domain):
    if domain not in ('primary','stress'):raise ValueError('Fixed validation domain required')
    settings=_read(root/'config.json');c=settings['base_config']
    if validate_settings(c)!=VERSION:raise ValueError('Synthetic v2 bank requires explicit opt-in')
    if settings['validation_identity_probability']!=.05:raise ValueError('Synthetic v2 identity policy mismatch')
    seed=settings['validation_seed'] if domain=='primary' else settings['stress_seed']
    if type(seed) is not int or seed<0:raise ValueError('Nonnegative integer bank seed required')
    if settings['validation_seed']==settings['stress_seed']:raise ValueError('Separate validation and stress seeds required')
    return (root/('validation_bank' if domain=='primary' else 'stress_bank'),seed)


def verify_bank(root,domain):
    root=Path(root);bank,seed=_bank_settings(root,domain);proof=_read(bank/'manifest.json')
    rows=_read(root/'split_manifest.json')['val'];ids=[r['patch_id'] for r in rows]
    expected={f'{kind}/{pid}.{extension}' for kind,extension in (('masks','npy'),('metadata','json')) for pid in ids}
    if (proof.get('generator')!=VERSION or proof.get('policy')!=policy() or proof.get('domain')!=domain
            or proof.get('seed')!=seed or proof.get('patch_ids')!=ids or set(proof['files'])!=expected):
        raise ValueError('Synthetic v2 bank provenance changed')
    for relative,sha in proof['files'].items():
        if digest(bank/relative)!=sha:raise ValueError('Synthetic v2 validation bank changed: '+relative)
    return proof


def prepare_banks(root):
    root=Path(root);base=_base(root)
    for domain in ('primary','stress'):
        bank,seed=_bank_settings(root,domain)
        if (bank/'manifest.json').exists():verify_bank(root,domain);continue
        if bank.exists() and any(bank.iterdir()):raise ValueError('Incomplete validation bank; use a new empty destination')
        files={};operations={};difficulties={};fallbacks=0
        for index,row in enumerate(base.rows):
            # Cycle replica assignment across patches; there is one fixed mask
            # per patch per bank, not four duplicated patch IDs in evaluation.
            replica=int(row['patch_id'])%4
            sample=_sample(base.native(index),seed,0,replica,domain);pid=row['patch_id']
            mask=bank/f'masks/{pid}.npy';meta=bank/f'metadata/{pid}.json'
            save_array(mask,sample['coarse_mask'].numpy().astype(np.uint8));save_json(meta,sample['metadata'])
            for path in (mask,meta):files[str(path.relative_to(bank))]=digest(path)
            op=sample['metadata']['synthetic_operation'];operations[op]=operations.get(op,0)+1
            severity=sample['metadata']['synthetic_v2'];band=severity['requested_band']
            difficulties[band]=difficulties.get(band,0)+1;fallbacks+=int(not severity['in_band'])
        save_json(bank/'manifest.json',dict(generator=VERSION,policy=policy(),domain=domain,seed=seed,
                  patch_ids=[r['patch_id'] for r in base.rows],files=files,operations=operations,
                  difficulties=difficulties,fallbacks=fallbacks,used_for_selection=domain=='primary',producer_predictions_accessed=False))
        verify_bank(root,domain)


class FixedSyntheticV2Validation(Dataset):
    def __init__(self,root,domain):
        self.root=Path(root);self.domain=domain;self.proof=verify_bank(self.root,domain)
        self.base=_base(self.root);self.bank,_=_bank_settings(self.root,domain)
        self.rows=self.base.rows;self.patch_ids=self.base.patch_ids
        self.model_size=self.base.model_size;self.pad_width=self.base.pad_width
    def __len__(self):return len(self.base)
    def set_epoch(self,epoch):
        if epoch!=0:raise ValueError('Validation corruption bank must remain fixed')
    def native(self,index):
        sample=self.base.native(index);pid=sample['metadata']['patch_id']
        mask=np.load(self.bank/f'masks/{pid}.npy',allow_pickle=False);meta=_read(self.bank/f'metadata/{pid}.json')
        detail=meta.get('synthetic_v2',{})
        if (meta.get('patch_id')!=pid or meta.get('geographic_fold')!=self.rows[0]['fold'] or meta.get('synthetic_epoch')!=0
                or meta.get('synthetic_generator')!=VERSION or detail.get('domain')!=self.domain
                or mask.shape!=sample['target'].shape or not np.isin(mask,[0,1]).all()
                or mask[~sample['valid_mask'].numpy()].any()):raise ValueError('Invalid fixed synthetic v2 corruption')
        sample['coarse_mask']=torch.from_numpy(mask.astype(bool));sample['coarse_probability']=mask.astype(np.float32)
        sample['metadata']={**sample['metadata'],**meta};return sample
    def __getitem__(self,index):return crop_triplet(self.native(index),self.model_size,self.pad_width,False)


def validation_dataset(root,domain='primary'):return FixedSyntheticV2Validation(root,domain)
