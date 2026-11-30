"""Behavioral tests for the producer-free v2 corruption distribution."""
import json
import unittest

import numpy as np
from scipy import ndimage

from parcel_segrefiner.synthetic_v2 import generate_mask, apply_operation, policy


class SyntheticV2Tests(unittest.TestCase):
    def fixture(self):
        target=np.zeros((64,64),bool)
        target[8:26,7:25]=True;target[8:26,37:55]=True
        target[38:56,12:30]=True;target[38:56,39:57]=True
        valid=np.ones_like(target);valid[:2]=False
        return target,valid

    def test_distribution_is_stratified_and_changes_by_epoch_without_access_order_dependence(self):
        target,valid=self.fixture();counts={}
        for epoch in range(1,21):
            samples=[generate_mask(target,valid,42,epoch,17,r) for r in range(4)]
            bands=[m['requested_band'] for _,m in samples]
            self.assertEqual(bands.count('medium'),2);self.assertEqual(bands.count('strong'),1)
            for band in bands:counts[band]=counts.get(band,0)+1
            for r in reversed(range(4)):
                again,meta=generate_mask(target,valid,42,epoch,17,r)
                np.testing.assert_array_equal(samples[r][0],again);self.assertEqual(samples[r][1],meta)
        self.assertEqual(counts,dict(identity=4,light=16,medium=40,strong=20))
        a=[generate_mask(target,valid,42,1,17,r)[0].tobytes() for r in range(4)]
        b=[generate_mask(target,valid,42,2,17,r)[0].tobytes() for r in range(4)]
        self.assertNotEqual(a,b)

    def test_nonidentity_samples_meet_requested_difficulty_or_report_bounded_fallback(self):
        target,valid=self.fixture();accepted=0
        for pid in range(12):
            for r in range(4):
                mask,meta=generate_mask(target,valid,42,1,pid,r)
                intersection=(mask&target&valid).sum();union=((mask|target)&valid).sum()
                measured=intersection/union if union else 1.
                self.assertAlmostEqual(meta['iou'],measured)
                self.assertLessEqual(meta['attempts'],16)
                if meta['requested_band']=='identity':
                    np.testing.assert_array_equal(mask,target&valid)
                elif meta['in_band']:
                    accepted+=1
                    lo,hi=policy()['iou_bands'][meta['requested_band']]
                    self.assertGreaterEqual(measured,lo);self.assertLessEqual(measured,hi)
                else:self.assertEqual(meta['fallback'],'closest_candidate')
                json.dumps(meta,allow_nan=False)
        self.assertGreater(accepted,35)

    def test_region_operators_change_topology_without_moving_image_or_target(self):
        target=np.zeros((64,64),bool);target[12:30,8:26]=True;target[12:30,38:56]=True
        valid=np.ones_like(target);original=target.copy()
        removed=apply_operation(target,target,valid,np.random.default_rng(3),'component_drop',1.)
        self.assertEqual(ndimage.label(removed)[1],1)
        self.assertGreater(removed.sum(),0);self.assertLess(removed.sum(),target.sum())
        joined=apply_operation(target,target,valid,np.random.default_rng(3),'merge',1.)
        self.assertEqual(ndimage.label(joined)[1],1);self.assertGreater(joined.sum(),target.sum())
        split=apply_operation(target,target,valid,np.random.default_rng(3),'split',1.)
        self.assertGreater(ndimage.label(split)[1],2)
        added=apply_operation(target,target,valid,np.random.default_rng(3),'region_add',1.)
        self.assertTrue((added&~target).any())
        np.testing.assert_array_equal(target,original)

    def test_void_cannot_influence_generation_or_escape_into_masks(self):
        target,valid=self.fixture();valid[5:32,5:29]=False
        contaminated=target.copy();contaminated[~valid]=True
        clean=target&valid
        for r in range(4):
            a,ma=generate_mask(clean,valid,42,3,7,r)
            b,mb=generate_mask(contaminated,valid,42,3,7,r)
            np.testing.assert_array_equal(a,b);self.assertEqual(ma,mb)
            self.assertFalse(a[~valid].any())

    def test_stress_recipes_are_disjoint_from_train_and_primary(self):
        p=policy();train={tuple(r) for r in p['recipes']['train']};stress={tuple(r) for r in p['recipes']['stress']}
        self.assertFalse(train&stress);self.assertTrue(all(len(r)<=2 for r in train));self.assertTrue(all(len(r)==3 for r in stress))
        target,valid=self.fixture()
        for domain in ('train','primary','stress'):
            _,meta=generate_mask(target,valid,42,0,7,0,domain)
            recipes=stress if domain=='stress' else train
            if meta['requested_band']!='identity':self.assertIn(tuple(meta['recipe']),recipes)

    def test_empty_full_tiny_and_all_void_are_explicit_and_finite(self):
        for shape in ((1,1),(8,8),(64,64)):
            for fill in (False,True):
                target=np.full(shape,fill);valid=np.ones(shape,bool)
                for r in range(4):
                    mask,meta=generate_mask(target,valid,42,1,1,r)
                    self.assertEqual(mask.shape,shape);self.assertEqual(mask.dtype,np.bool_)
                    self.assertLessEqual(meta['attempts'],16);json.dumps(meta,allow_nan=False)
                mask,meta=generate_mask(target,np.zeros(shape,bool),42,1,1,0)
                self.assertFalse(mask.any());self.assertEqual(meta['fallback'],'no_valid_pixels');self.assertFalse(meta['in_band'])
        for bad in (np.zeros((2,2,2)),np.zeros((0,0)),np.full((2,2),np.nan),np.full((2,2),2)):
            with self.assertRaises(ValueError):generate_mask(bad,np.ones_like(bad),42,1,7,0)
        for kwargs in (dict(epoch=-1),dict(replica=4),dict(domain='test'),dict(seed=-1)):
            args=dict(seed=42,epoch=1,patch_id=7,replica=0,domain='train');args.update(kwargs)
            with self.assertRaises(ValueError):generate_mask(*self.fixture(),**args)


if __name__=='__main__':unittest.main()
