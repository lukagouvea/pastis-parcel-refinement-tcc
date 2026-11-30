import unittest
import numpy as np

from parcel_segrefiner.pilot import select_validation_subset,pilot_split,confidence_diagnostics


class SubsetTests(unittest.TestCase):
    def test_reproducible_selection_is_order_independent_and_covers_coarse_areas(self):
        rows=[{'patch_id':i,'fold':4,'coarse_area':area} for i,area in enumerate([0,5,700,2000,5000]*20)]
        a=select_validation_subset(rows,20,42)
        b=select_validation_subset(list(reversed(rows)),20,42)
        self.assertEqual([r['patch_id'] for r in a],[r['patch_id'] for r in b])
        self.assertEqual(len({r['patch_id'] for r in a}),20)
        self.assertEqual({r['coarse_area'] for r in a},{0,5,700,2000,5000})

    def test_test_fold_or_train_fold_cannot_enter_validation_subset(self):
        for fold in (1,2,3,5):
            with self.assertRaises(ValueError):select_validation_subset([{'patch_id':1,'fold':fold,'coarse_area':5}],1,42)

    def test_training_is_not_subsampled_and_test_rows_are_not_copied(self):
        train=[{'patch_id':i,'fold':i%3+1,'coarse_area':1000} for i in range(20)]
        val=[{'patch_id':100+i,'fold':4,'coarse_area':1000} for i in range(10)]
        manifest={'rows':{'train':train,'val':val,'test':[{'patch_id':999,'fold':5}]}}
        result=pilot_split(manifest,4,42)
        self.assertEqual(result['train'],train)
        self.assertEqual(result['val_full'],val)
        self.assertEqual(len(result['val_subset']),4)
        self.assertNotIn('test',result)


class ConfidenceTests(unittest.TestCase):
    def test_ap_changes_with_confidence_even_when_masks_are_identical(self):
        target=np.array([[1,0,0,0,0]],dtype=np.uint8)
        mask=np.array([[1,0,0,0,1]],dtype=np.uint8)
        coarse_scores=np.array([[.9,0,0,0,.1]])
        refined_scores=np.array([[.1,0,0,0,.9]])
        d=confidence_diagnostics(mask,mask,target,coarse_scores,refined_scores)
        self.assertEqual(d['coarse_mask_coarse_score_ap50'],1.)
        self.assertEqual(d['refined_mask_coarse_score_ap50'],1.)
        self.assertEqual(d['coarse_mask_refined_score_ap50'],.5)
        self.assertEqual(d['refined_mask_refined_score_ap50'],.5)
        self.assertEqual(d['changed_valid_pixels'],0)

    def test_void_changes_are_excluded_from_mask_and_confidence_diagnostics(self):
        target=np.array([[1,0,19]],dtype=np.uint8)
        coarse=np.array([[1,0,0]],dtype=np.uint8)
        refined=np.array([[1,0,1]],dtype=np.uint8)
        prob=np.array([[.8,.1,.9]])
        d=confidence_diagnostics(coarse,refined,target,prob,prob)
        self.assertEqual(d['changed_valid_pixels'],0)
        self.assertEqual(d['valid_pixels'],2)
        self.assertEqual(d['refined_mask_refined_score_ap50'],1.)


if __name__=='__main__':unittest.main()
