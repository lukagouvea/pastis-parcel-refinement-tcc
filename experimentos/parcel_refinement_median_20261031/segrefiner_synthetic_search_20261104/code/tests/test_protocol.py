import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
import torch

from parcel_hrnet.targets import make_target
from parcel_hrnet.metrics import BinaryMetrics, object_ap_ar
from parcel_hrnet.data import load_rows, PastisDataset, split_rows
from parcel_hrnet.engine import masked_loss, export_prediction, make_loader, digest
from scripts.run_hrnet import verify_inputs, exclusive_lock


class TargetTests(unittest.TestCase):
    def test_distinguishes_adjacent_parcels_of_same_crop(self):
        semantic = np.ones((3, 4), dtype=int) * 3
        instances = np.array([[1, 1, 2, 2]] * 3)
        result = make_target(semantic, instances)
        np.testing.assert_array_equal(result, [[1, 2, 2, 1]] * 3)

    def test_background_border_marks_all_four_window_pixels(self):
        result = make_target(np.array([[0, 1], [0, 1]]), np.array([[0, 4], [0, 4]]))
        np.testing.assert_array_equal(result, [[2, 2], [2, 2]])

    def test_void_does_not_create_margin_and_remains_ignored(self):
        result = make_target(np.array([[1, 19], [1, 19]]), np.array([[4, 9], [4, 9]]))
        np.testing.assert_array_equal(result, [[1, 19], [1, 19]])

    def test_void_survives_real_margin(self):
        result = make_target(np.array([[1, 19], [2, 2]]), np.array([[1, 9], [2, 2]]))
        np.testing.assert_array_equal(result, [[2, 19], [2, 2]])


class MetricTests(unittest.TestCase):
    def test_binary_scores_collapse_margin_and_ignore_void(self):
        target = np.array([[1, 1], [2, 19]])
        a = BinaryMetrics()
        a.update(np.array([[1, 0], [1, 1]]), target, np.ones((2, 2)))
        values = a.compute()
        self.assertAlmostEqual(values['iou'], 1 / 3)
        self.assertAlmostEqual(values['precision'], .5)
        self.assertAlmostEqual(values['recall'], .5)
        b = BinaryMetrics()
        b.update(np.array([[1, 0], [1, 0]]), target, np.ones((2, 2)))
        self.assertEqual(values, b.compute())

    def test_perfect_objects_and_missing_prediction(self):
        target = np.array([[1, 0, 1], [0, 0, 0]])
        perfect = BinaryMetrics()
        perfect.update(target, target, target.astype(float))
        for key in ('iou', 'precision', 'recall', 'ap', 'ar'):
            self.assertAlmostEqual(perfect.compute()[key], 1.)
        self.assertEqual(perfect.compute()['gtc'], 0.)
        missing = BinaryMetrics()
        missing.update(np.zeros_like(target), target, np.zeros_like(target, dtype=float))
        self.assertEqual(missing.compute()['gtc'], 1.)
        self.assertEqual(missing.compute()['ap'], 0.)
        self.assertEqual(missing.compute()['ar'], 0.)

    def test_ap_score_order_and_strict_half_iou(self):
        truth = np.array([[1, 0, 0, 0, 0]])
        pred = np.array([[1, 0, 0, 0, 1]])
        ap, ar, _, _ = object_ap_ar(pred, truth, np.array([[.4, 0, 0, 0, .9]]))
        self.assertAlmostEqual(ap, .5)
        self.assertAlmostEqual(ar, 1.)
        ap, ar, _, _ = object_ap_ar(np.array([[1, 1]]), np.array([[1, 0]]), np.ones((1, 2)))
        self.assertEqual((ap, ar), (0., 0.))

    def test_all_void_has_no_evaluable_patches(self):
        meter = BinaryMetrics()
        meter.update(np.ones((2, 2)), np.full((2, 2), 19), np.ones((2, 2)))
        self.assertEqual(meter.compute()['patches'], 0)
        self.assertIsNone(meter.compute()['iou'])


class DataTests(unittest.TestCase):
    def test_first_acquisition_is_selected_and_void_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for directory in ('DATA_S2', 'ANNOTATIONS', 'INSTANCE_ANNOTATIONS'):
                (root / directory).mkdir()
            np.save(root / 'DATA_S2/S2_1.npy', np.stack([np.full((10, 2, 2), 3), np.full((10, 2, 2), 99)]))
            np.save(root / 'ANNOTATIONS/TARGET_1.npy', np.array([[[1, 19], [1, 19]]]))
            np.save(root / 'INSTANCE_ANNOTATIONS/INSTANCES_1.npy', np.ones((2, 2)))
            row = {'patch_id': 1, 'fold': 1, 'dates': [20180101, 20180201]}
            item = PastisDataset(root, [row], np.zeros(10), np.ones(10))[0]
            np.testing.assert_array_equal(item['image'].numpy(), np.full((10, 2, 2), 3))
            np.testing.assert_array_equal(item['target'].numpy(), [[1, 19], [1, 19]])
            self.assertEqual(item['timestamp'], '20180101')

    def test_each_patch_is_held_out_once_and_validation_disjoint(self):
        rows = [{'patch_id': i, 'fold': i, 'dates': [20180101]} for i in range(1, 6)]
        test_ids = []
        for fold in range(1, 6):
            splits = split_rows(rows, fold)
            sets = {k: {r['patch_id'] for r in v} for k, v in splits.items()}
            self.assertFalse(sets['train'] & sets['val'])
            self.assertFalse(sets['train'] & sets['test'])
            self.assertFalse(sets['val'] & sets['test'])
            self.assertEqual(len(sets['train']), 3)
            test_ids.extend(sets['test'])
        self.assertEqual(sorted(test_ids), [1, 2, 3, 4, 5])


class TrainingTests(unittest.TestCase):
    def test_duplicate_fold_execution_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'fold.lock'
            with exclusive_lock(path):
                with self.assertRaises(BlockingIOError):
                    with exclusive_lock(path):
                        self.fail('Two writers entered the same fold')
            with exclusive_lock(path):
                pass

    def test_resume_keeps_next_epoch_shuffle_with_persistent_workers(self):
        settings = {'batch_size': 3, 'eval_batch_size': 3, 'num_workers': 1}
        generator = torch.Generator().manual_seed(17)
        loader = make_loader(list(range(15)), settings, True, generator)
        list(loader)
        checkpoint_rng = generator.get_state()
        uninterrupted = torch.cat(list(loader)).tolist()
        restored = torch.Generator()
        restored.set_state(checkpoint_rng)
        resumed = torch.cat(list(make_loader(list(range(15)), settings, True, restored))).tolist()
        self.assertEqual(resumed, uninterrupted)

    def test_input_audit_rejects_modified_cache_and_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for kind in ('images', 'targets'):
                (root / 'inputs' / kind).mkdir(parents=True)
                np.save(root / 'inputs' / kind / '1.npy', np.ones((2, 2)))
            manifest = {'rows': [{'patch_id': 1, 'image_sha256': digest(root / 'inputs/images/1.npy'), 'target_sha256': digest(root / 'inputs/targets/1.npy')}]}
            path = root / 'inputs/manifest.json'
            path.write_text(json.dumps(manifest))
            (root / 'input_provenance.json').write_text(json.dumps({'manifest_sha256': digest(path)}))
            verify_inputs(root)
            np.save(root / 'inputs/targets/1.npy', np.zeros((2, 2)))
            with self.assertRaises(ValueError):
                verify_inputs(root)
            manifest['rows'] = []
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                verify_inputs(root)

    def test_all_void_loss_is_finite_and_differentiable(self):
        logits = torch.zeros((1, 3, 2, 2), requires_grad=True)
        loss, count = masked_loss(logits, torch.full((1, 2, 2), 19))
        self.assertEqual(count, 0)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_export_rejects_non_held_out_patch_and_collapses_margin(self):
        with tempfile.TemporaryDirectory() as folder:
            config = {'folds': {'train': [1, 2, 3], 'val': [4], 'test': [5]}, 'checkpoint_sha256': 'abc', 'epoch': 2, 'producer_fold': 1}
            with self.assertRaises(ValueError):
                export_prediction(folder, 1, 4, '20180101', np.zeros((2, 2), dtype=np.uint8), np.ones((3, 2, 2)) / 3, config)
            export_prediction(folder, 2, 5, '20180101', np.array([[0, 1], [2, 1]], dtype=np.uint8), np.ones((3, 2, 2)) / 3, config)
            mask = np.load(Path(folder) / 'masks/2.npy')
            np.testing.assert_array_equal(mask, [[0, 1], [0, 1]])
            info = json.loads((Path(folder) / 'metadata/2.json').read_text())
            self.assertEqual(info['timestamp_index'], 0)
            self.assertEqual(info['geographic_fold'], 5)
            self.assertEqual(info['checkpoint_sha256'], 'abc')


if __name__ == '__main__':
    unittest.main()
