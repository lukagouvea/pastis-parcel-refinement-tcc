import unittest
import json
from pathlib import Path
import tempfile

import numpy as np

from parcel_segrefiner.scoring import compare_patch, summarize_comparison, validate_score_config


class ScoreComparisonTests(unittest.TestCase):
    def fixture(self):
        target = np.zeros((8, 8), np.uint8)
        target[1:3, 1:3] = 1
        mask = target == 1
        mask[5:7, 5:7] = True
        coarse = mask.copy()
        cp = np.zeros((8, 8), np.float32)
        rp = cp.copy()
        cp[1:3, 1:3] = .9
        cp[5:7, 5:7] = .6
        rp[1:3, 1:3] = .6
        rp[5:7, 5:7] = .9
        return coarse, mask, target, cp, rp

    def test_scores_reorder_objects_without_changing_mask_or_recall(self):
        coarse, mask, target, cp, rp = self.fixture()
        before = mask.copy()
        result = compare_patch(coarse, mask, target, cp, rp, [0., .25, .5, .75, 1.])
        self.assertEqual(result['coarse']['all']['ap50'], 1.)
        self.assertEqual(result['variants']['0']['all']['ap50'], .5)
        self.assertEqual(result['variants']['1']['all']['ap50'], 1.)
        self.assertEqual(result['variants']['0.25']['all']['ap50'], .5)
        self.assertEqual(result['variants']['0.75']['all']['ap50'], 1.)
        for variant in result['variants'].values():
            self.assertEqual(variant['all']['ar50'], 1.)
            self.assertEqual(variant['small']['ap50'], variant['all']['ap50'])
            self.assertEqual(variant['medium']['ap50'], 0.)
        np.testing.assert_array_equal(mask, before)

    def test_void_prediction_never_enters_object_ranking(self):
        coarse, mask, target, cp, rp = self.fixture()
        target[4:, :] = 19
        result = compare_patch(coarse, mask, target, cp, rp, [0., 1.])
        for variant in result['variants'].values():
            self.assertEqual(variant['all']['ap50'], 1.)
            self.assertEqual(variant['all']['n_pred'], 1)
        target[:] = 19
        result = compare_patch(coarse, mask, target, cp, rp, [0., 1.])
        self.assertFalse(result['coarse']['all']['evaluable'])

    def test_empty_masks_are_included_as_zero_ap(self):
        coarse, mask, target, cp, rp = self.fixture()
        empty = np.zeros_like(mask)
        row = compare_patch(empty, empty, target, cp, np.zeros_like(rp), [0., 1.])
        summary = summarize_comparison([row], [0., 1.], bootstrap_repetitions=100, seed=42)
        self.assertEqual(summary['patches'], 1)
        self.assertEqual(summary['variants']['1']['all']['ap50'], 0.)
        self.assertEqual(summary['selected_alpha'], 1.)

    def test_macro_average_and_paired_uncertainty_are_reproducible(self):
        a = compare_patch(*self.fixture(), [0., 1.])
        coarse, mask, target, cp, rp = self.fixture()
        b = compare_patch(coarse, mask, target, rp, cp, [0., 1.])
        result = summarize_comparison([a, b], [0., 1.], bootstrap_repetitions=1000, seed=42)
        self.assertEqual(result['variants']['0']['all']['ap50'], .75)
        self.assertEqual(result['variants']['1']['all']['ap50'], .75)
        self.assertEqual(result['selected_alpha'], 1.)
        self.assertEqual(result['variants']['1']['delta_vs_coarse']['ci95'], [0., 0.])
        self.assertEqual(result, summarize_comparison([a, b], [0., 1.], bootstrap_repetitions=1000, seed=42))

    def test_mismatched_or_invalid_probabilities_rejected(self):
        values = list(self.fixture())
        for probability in [np.zeros((4, 4)), np.full((8, 8), np.nan), np.full((8, 8), 1.1)]:
            with self.subTest(shape=probability.shape), self.assertRaises(ValueError):
                compare_patch(*values[:3], probability, values[4], [0., 1.])


class ConfigurationTests(unittest.TestCase):
    def test_fixed_validation_and_alpha_grid(self):
        rows = [dict(patch_id=7, fold=4)]
        validate_score_config(rows, [0., .25, .5, .75, 1.])
        for invalid in [[dict(patch_id=7, fold=5)], rows*2, []]:
            with self.assertRaises(ValueError):
                validate_score_config(invalid, [0., 1.])
        for invalid in [[0., 1.1], [0., np.nan, 1.], [0., 0., 1.], [.5], [0., float('inf'), 1.]]:
            with self.assertRaises(ValueError):
                validate_score_config(rows, invalid)


class CacheAndProvenanceTests(unittest.TestCase):
    def test_saved_prediction_is_bound_to_checkpoint_and_detects_tampering(self):
        from scripts.run_segrefiner_score_comparison import save_prediction, read_prediction

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            probability = np.full((8, 8), .6, np.float32)
            mask = probability >= .5
            save_prediction(root, 7, mask, probability, 'checkpoint_a')
            loaded_mask, loaded_probability = read_prediction(root, 7, 'checkpoint_a')
            np.testing.assert_array_equal(loaded_mask, mask)
            np.testing.assert_array_equal(loaded_probability, probability)
            with self.assertRaises(ValueError):
                read_prediction(root, 7, 'checkpoint_b')
            np.save(root / 'validation/probabilities/7.npy', probability * .9)
            with self.assertRaises(ValueError):
                read_prediction(root, 7, 'checkpoint_a')

    def test_invalid_mask_probability_pair_is_not_exported(self):
        from scripts.run_segrefiner_score_comparison import save_prediction

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(ValueError):
                save_prediction(root, 7, np.ones((8,8), bool), np.zeros((8,8), np.float32), 'signature')
            self.assertFalse((root / 'validation/metadata/7.json').exists())

    def test_verification_catches_modified_frozen_code_and_checkpoint(self):
        from scripts.run_segrefiner_score_comparison import digest, save_json, verify

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            code = root / 'code.py';code.write_text('original')
            checkpoint = root / 'checkpoint.pth';checkpoint.write_text('weights')
            save_json(root / 'config.json', dict(alphas=[0.,1.]))
            save_json(root / 'validation_manifest.json', [dict(patch_id=7,fold=4)])
            files = {name:digest(root / name) for name in ('code.py','config.json','validation_manifest.json')}
            save_json(root / 'source_provenance.json', dict(files=files, external_files={str(checkpoint):digest(checkpoint)}))
            verify(root)
            code.write_text('modified')
            with self.assertRaises(ValueError):verify(root)
            code.write_text('original');checkpoint.write_text('changed')
            with self.assertRaises(ValueError):verify(root)


if __name__ == '__main__':
    unittest.main()
