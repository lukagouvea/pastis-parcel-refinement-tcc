import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from parcel_hrnet.engine import digest, save_json
from test_mixed_producers import fixture
from test_cascade_agnostic import TinyCascade


def real_fixture(root):
    from parcel_mixed.campaign import read
    settings, splits = fixture(root)
    settings['mixture_ratio'] = dict(real=1., synthetic_strong=0.)
    settings['training'].update(real_only=True, loss='bce_edge',
        mixed_coarse_ratio=settings['mixture_ratio'],
        conditional_real_producer_probability=dict(hrnet=.5, unet2d=.5))
    save_json(root/'config.json', settings)
    proof = read(root/'source_provenance.json')
    proof['files']['config.json'] = digest(root/'config.json')
    save_json(root/'source_provenance.json', proof)
    return settings, splits


class RealOnlyTests(unittest.TestCase):
    def test_all_five_slots_use_aligned_real_masks_without_synthetic_calls(self):
        from parcel_mixed.producers import ProducerMixedCascade, producer_for, source_audit
        from parcel_mixed.producer_campaign import verify_source_audit
        with tempfile.TemporaryDirectory() as f:
            settings, splits = real_fixture(Path(f))
            data = ProducerMixedCascade(settings['producers'], splits['train'], augment=False, real_only=True)
            data.set_epoch(3)
            with patch('parcel_mixed.producers.aggressive_mask', side_effect=AssertionError('Synthetic generated')):
                first = {}
                for i in reversed(range(len(data))):
                    sample = data.native(i); pid = sample['metadata']['patch_id']
                    producer = producer_for(42, 3, int(pid), i % 5, slots=5)
                    self.assertEqual(sample['metadata']['mixture_source'], producer+'_oof')
                    base = Path(settings['producers'][producer])/'coarse/official_out_of_fold'
                    np.testing.assert_array_equal(sample['coarse_mask'], np.load(base/f'masks/{pid}.npy'))
                    np.testing.assert_array_equal(sample['coarse_probability'], np.load(base/f'probabilities/{pid}.npy')[1])
                    first[i] = sample['coarse_mask'].clone()
            audit = source_audit(data)
            self.assertEqual(len(data), 5*len(splits['train']))
            self.assertEqual(audit['synthetic_records'], [])
            self.assertEqual(audit['counts']['synthetic_strong'], 0)
            verify_source_audit(audit, splits['train'], 42, 3, real_only=True)
            with self.assertRaises(ValueError): verify_source_audit(audit, splits['train'], 42, 3)
            bad = copy.deepcopy(audit); bad['records'][-1]['source'] = 'synthetic_strong'
            with self.assertRaises(ValueError): verify_source_audit(bad, splits['train'], 42, 3, real_only=True)
            data.set_epoch(3)
            for i in range(len(data)): torch.testing.assert_close(data.native(i)['coarse_mask'], first[i], rtol=0, atol=0)
            draws = [producer_for(42,e,p,s,slots=5) for e in range(1,5) for p in range(100) for s in range(5)]
            self.assertTrue(.45 < draws.count('hrnet')/len(draws) < .55)

    def test_real_training_and_both_tests_keep_synthetic_warm_start(self):
        from parcel_mixed import producer_training as e
        from parcel_mixed.campaign import read
        with tempfile.TemporaryDirectory() as f:
            root=Path(f); settings, splits=real_fixture(root)
            with patch('parcel_mixed.engine.build_cascade',lambda p,m,d:TinyCascade().to(d)), \
                    patch('parcel_mixed.producers.aggressive_mask',side_effect=AssertionError('Synthetic generated')):
                result=e.train(root)
                self.assertTrue(result['warm_start_verified'])
                self.assertEqual(result['warm_start_sha256'], digest(settings['training']['warm_start']))
                for producer in ['hrnet','unet2d']:
                    self.assertEqual(e.test(root,producer)['checkpoint_sha256'], result['best_checkpoint_sha256'])
            for epoch in range(1,result['completed_epoch']+1):
                audit=read(root/f'training/source_epochs/epoch_{epoch:02d}.json')
                self.assertEqual(audit['counts']['synthetic_strong'],0)
                self.assertEqual(sum(audit['counts'].values()),5*len(splits['train']))
            e.verify_training(root)

    def test_real_preflight_requires_both_real_sources_and_rejects_synthetic(self):
        from scripts.run_cascade_mixed_producers import validate_preflight
        with tempfile.TemporaryDirectory() as f:
            root=Path(f);real_fixture(root)
            proof=dict(valid=True,source_sha256=digest(root/'source_provenance.json'),finite=True,
                warm_start_verified=True,loss='bce_edge',sources=['hrnet_oof','unet2d_oof'],
                head_update_l1=.1,extra_band_updates=[.1]*7)
            validate_preflight(root,proof)
            for sources in [['hrnet_oof'],['hrnet_oof','unet2d_oof','synthetic_strong']]:
                with self.assertRaises(ValueError):validate_preflight(root,{**proof,'sources':sources})

    def test_real_only_resume_replays_weights_optimizer_and_source_audit(self):
        from parcel_mixed import producer_training as e
        from parcel_mixed.campaign import read
        with tempfile.TemporaryDirectory() as f:
            roots=[Path(f)/name for name in ['direct','resumed']]
            for root in roots:real_fixture(root)
            actual=e.optimize_epoch
            def interrupted(*args,**kwargs):
                if args[6]==2:raise RuntimeError('interrupted epoch2')
                return actual(*args,**kwargs)
            with patch('parcel_mixed.engine.build_cascade',lambda p,m,d:TinyCascade().to(d)):
                e.train(roots[0])
                with patch.object(e,'optimize_epoch',interrupted):
                    with self.assertRaisesRegex(RuntimeError,'interrupted epoch2'):e.train(roots[1])
                e.train(roots[1])
            a,b=[torch.load(root/'training/last_checkpoint.pt',weights_only=False) for root in roots]
            for key,value in a['model'].items():torch.testing.assert_close(value,b['model'][key],rtol=0,atol=0)
            for param,state in a['optimizer']['state'].items():
                for key,value in state.items():torch.testing.assert_close(value,b['optimizer']['state'][param][key],rtol=0,atol=0)
            self.assertEqual(a['scheduler'],b['scheduler'])
            for epoch in [1,2]:
                audits=[read(root/f'training/source_epochs/epoch_{epoch:02d}.json') for root in roots]
                self.assertEqual(audits[0],audits[1])


if __name__=='__main__': unittest.main()
