"""Synthetic-mask diversity with a common optimization budget for CascadePSP."""
import json
from pathlib import Path

import numpy as np

from parcel_hrnet.engine import digest,save_json
from parcel_segrefiner.curriculum import SyntheticCoarseDataset
from parcel_segrefiner.synthetic_search import selection_score,score_full_validation
from .data import CascadeDataset


def synthetic_candidates(settings):
    if settings['inputs']!=['rgb','10bands']:raise ValueError('Paired RGB/ten-band inputs required')
    counts=settings['coarse_counts'];budget=settings['exposures_per_patch']
    if type(budget) is not int or budget<1:raise ValueError('Positive integer exposure budget required')
    if (not counts or len(set(counts))!=len(counts)
            or any(type(n) is not int or n<1 or n>budget or budget%n for n in counts)):
        raise ValueError('Pool sizes must be distinct positive divisors of the exposure budget')
    if type(settings['include_oof_control']) is not bool:raise ValueError('Explicit OOF-control flag required')
    values=counts+([0] if settings['include_oof_control'] else [])
    return [dict(name=f'{mode}_synthetic_{n}' if n else f'{mode}_oof_control',input=mode,loss='bce',
                 coarses_per_patch=n,coarse_source='synthetic' if n else 'oof') for n in values for mode in settings['inputs']]


class BalancedCoarseDataset(CascadeDataset):
    def __init__(self,coarse_run,rows,mode,coarses_per_patch,exposures_per_patch=16,augment=True,seed=42,identity_probability=.1):
        if not rows or any(row['fold'] not in (1,2,3) for row in rows):raise ValueError('Only folds 1–3 may train')
        if type(exposures_per_patch) is not int or exposures_per_patch<1:raise ValueError('Invalid exposure budget')
        n=coarses_per_patch
        if type(n) is not int or n<0 or n>exposures_per_patch or (n and exposures_per_patch%n):raise ValueError('Invalid pool size')
        super().__init__(coarse_run,rows,mode,augment,seed=seed,load_coarse=not n)
        self.exposures_per_patch=exposures_per_patch;self.coarses_per_patch=n
        self.synthetic=None if not n else SyntheticCoarseDataset(CascadeDataset(coarse_run,rows,mode,load_coarse=False),n,seed,identity_probability)

    def __len__(self):return len(self.rows)*self.exposures_per_patch

    def set_epoch(self,epoch):
        super().set_epoch(epoch)
        if self.synthetic is not None:self.synthetic.set_epoch(epoch)

    def native(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        patch,exposure=divmod(index,self.exposures_per_patch)
        if self.synthetic is None:return super().native(patch)
        return self.synthetic.native(patch*self.coarses_per_patch+exposure%self.coarses_per_patch)


def dataset_for_training(settings,candidate,rows):
    return BalancedCoarseDataset(settings['coarse_run'],rows,candidate['input'],candidate['coarses_per_patch'],
                                  settings['exposures_per_patch'],seed=settings['training']['seed'],
                                  identity_probability=settings['identity_probability'])


def verify_completed(run,summary):
    campaign=run.parent.parent;settings=json.loads((campaign/'config.json').read_text())
    matches=[c for c in synthetic_candidates(settings) if c['name']==run.name]
    if len(matches)!=1 or any(summary.get(key)!=value for key,value in matches[0].items()):
        raise ValueError('Candidate identity changed')
    seal=json.loads((run/'completion.json').read_text())
    if digest(run/'summary.json')!=seal['summary_sha256'] or digest(run/'config.json')!=seal['config_sha256']:
        raise ValueError('Completed summary/config changed')
    full=run.parent.name=='full'
    if summary.get('full_training') is not full:raise ValueError('Training scope changed')
    if full and matches[0] not in json.loads((campaign/'selection.json').read_text())['winners']:
        raise ValueError('Full candidate no longer selected')
    expected={**settings['training'],'epochs':settings['full_epochs'] if full else settings['pilot_epochs'],'candidate':matches[0],'full_training':full,
              'initial_checkpoint':settings['initial_checkpoint']}
    if json.loads((run/'config.json').read_text())!=expected:raise ValueError('Candidate configuration mismatch')
    if digest(run/'best_model.pth')!=summary['checkpoint_sha256']:raise ValueError('Selected weights changed')
    if settings.get('validation_hrnet_reference'):
        from .strict_coarse import verify_validation_cache
        verify_validation_cache(campaign)
        if summary.get('validation_source_sha256')!=digest(campaign/'validation_coarse_provenance.json'):
            raise ValueError('Selected validation coarses changed')
    path=run/'validation_full/provenance_audit.json'
    if digest(path)!=summary['output_audit_sha256']:raise ValueError('Output audit changed')
    proof=json.loads(path.read_text())
    if (proof.get('valid') is not True or proof['source_provenance_sha256']!=digest(campaign/'source_provenance.json')
            or proof['checkpoint_sha256']!=summary['checkpoint_sha256']):raise ValueError('Output provenance mismatch')
    for relative,expected_sha in proof['files'].items():
        if digest(run/relative)!=expected_sha:raise ValueError('Validation artifact changed: '+relative)
    metrics=json.loads((run/'validation_full/metrics.json').read_text())
    if metrics!=summary['validation'] or not np.isclose(selection_score(metrics),summary['full_ap50_hrnet'],rtol=0,atol=1e-12):
        raise ValueError('Ranking differs from audited metrics')


def finalize(campaign,run,settings,candidate,dataset,result):
    scores=score_full_validation(run,dataset,settings['training'])
    if not np.isclose(selection_score(result['validation']),scores['variants']['1']['all']['ap50'],rtol=0,atol=1e-12):
        raise ValueError('Hybrid AP implementation mismatch')
    expected=set(dataset.patch_ids);files={}
    for folder in ('masks','probabilities','metadata'):
        suffix='.json' if folder=='metadata' else '.npy'
        paths=list((run/'validation_full'/folder).glob('*'+suffix))
        if {int(path.stem) for path in paths}!=expected:raise ValueError('Validation coverage mismatch')
        for path in paths:files[str(path.relative_to(run))]=digest(path)
    for pid in expected:
        mask=np.load(run/f'validation_full/masks/{pid}.npy',allow_pickle=False)
        probability=np.load(run/f'validation_full/probabilities/{pid}.npy',allow_pickle=False)
        if not np.array_equal(mask,probability>=.5):raise ValueError('Invalid probability/mask pair')
    for relative in ('validation_full/metrics.json','validation_full/score_per_patch.json'):
        files[relative]=digest(run/relative)
    signature=digest(campaign/'source_provenance.json')
    save_json(run/'validation_full/provenance_audit.json',dict(valid=True,patches=len(expected),geographic_fold=4,
              source_provenance_sha256=signature,checkpoint_sha256=result['checkpoint_sha256'],files=files))
    result.update(score_comparison=scores,full_ap50_hrnet=scores['variants']['1']['all']['ap50'],
                  training_samples_per_epoch=len(json.loads((campaign/'split_manifest.json').read_text())['train'])*settings['exposures_per_patch'],
                  exposures_per_patch=settings['exposures_per_patch'],source_provenance_sha256=signature,
                  initial_checkpoint_sha256=digest(settings['initial_checkpoint']),
                  output_audit_sha256=digest(run/'validation_full/provenance_audit.json'))
    save_json(run/'summary.json',result)
    save_json(run/'completion.json',dict(summary_sha256=digest(run/'summary.json'),config_sha256=digest(run/'config.json')))
    return result
