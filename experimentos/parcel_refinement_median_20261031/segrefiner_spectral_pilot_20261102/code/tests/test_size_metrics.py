import unittest
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from parcel_hrnet.size_metrics import ap_ar_by_size
from scripts.evaluate_ap_ar_sizes import evaluate_fold


class SizeMetricTests(unittest.TestCase):
    def test_area_boundaries_are_inclusive_at_1024_and_9216(self):
        for area, selected in [(1, 'small'), (1024, 'small'), (1025, 'medium'), (9216, 'medium'), (9217, None)]:
            with self.subTest(area=area):
                mask = np.ones((1, area), dtype=np.uint8)
                metrics = ap_ar_by_size(mask, mask, mask.astype(float))
                self.assertEqual(metrics['all']['ap50'], 1.)
                self.assertEqual(metrics['all']['ar50'], 1.)
                for scale in ('small', 'medium'):
                    expected = float(scale == selected)
                    self.assertEqual(metrics[scale]['ap50'], expected)
                    self.assertEqual(metrics[scale]['ar50'], expected)
                    self.assertEqual(metrics[scale]['n_pred'], int(scale == selected))
                    self.assertEqual(metrics[scale]['n_gt'], int(scale == selected))

    def test_prediction_and_reference_are_filtered_independently(self):
        target = np.ones((1, 1025), dtype=np.uint8)
        prediction = target.copy()
        prediction[0, -1] = 0
        metrics = ap_ar_by_size(prediction, target, np.ones(target.shape))
        self.assertEqual(metrics['all']['ap50'], 1.)
        self.assertEqual(metrics['small']['n_pred'], 1)
        self.assertEqual(metrics['small']['n_gt'], 0)
        self.assertEqual(metrics['small']['ap50'], 0.)
        self.assertEqual(metrics['medium']['n_pred'], 0)
        self.assertEqual(metrics['medium']['n_gt'], 1)
        self.assertEqual(metrics['medium']['ar50'], 0.)

    def test_void_is_removed_before_component_area_filtering(self):
        target = np.ones((1, 1025), dtype=np.uint8)
        target[0, -1] = 19
        prediction = np.ones(target.shape, dtype=np.uint8)
        metrics = ap_ar_by_size(prediction, target, np.ones(target.shape))
        self.assertEqual(metrics['small']['ap50'], 1.)
        self.assertEqual(metrics['small']['ar50'], 1.)
        self.assertEqual(metrics['medium']['n_gt'], 0)
        prediction[0, -1] = 0
        self.assertEqual(metrics, ap_ar_by_size(prediction, target, np.ones(target.shape)))

    def test_margin_is_background_and_diagonal_components_are_connected(self):
        target = np.array([[1, 2], [0, 1]], dtype=np.uint8)
        metrics = ap_ar_by_size(target, target, np.ones(target.shape))
        self.assertEqual(metrics['small']['n_gt'], 1)
        self.assertEqual(metrics['small']['ap50'], 1.)

    def test_all_void_is_excluded_from_patch_aggregation(self):
        target = np.full((2, 2), 19, dtype=np.uint8)
        metrics = ap_ar_by_size(np.ones((2, 2)), target, np.ones((2, 2)))
        self.assertFalse(metrics['all']['evaluable'])
        self.assertIsNone(metrics['small']['ap50'])


class SidecarTests(unittest.TestCase):
    def test_completed_queue_missing_results_must_not_finish_successfully(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p / 'inputs').mkdir()
            manifest = p / 'inputs/manifest.json'
            manifest.write_text(json.dumps({'rows': []}))
            (p / 'input_provenance.json').write_text(json.dumps({'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest()}))
            (p / 'config.json').write_text(json.dumps({'folds': [1]}))
            (p / 'queue_status.json').write_text(json.dumps({'status': 'completed'}))
            script = Path(__file__).resolve().parents[1] / 'scripts/evaluate_ap_ar_sizes.py'
            result = subprocess.run([sys.executable, str(script), '--campaign', str(p), '--watch'], capture_output=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)

    def test_saved_summary_does_not_hide_modified_target(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            def write(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))
            def sha(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()
            output = p / 'coarse/official_out_of_fold'
            for kind, array in [('masks', np.ones((2, 2), dtype=np.uint8)), ('probabilities', np.array([np.zeros((2,2)), np.ones((2,2)), np.zeros((2,2))]))]:
                (output / kind).mkdir(parents=True)
                np.save(output / kind / '1.npy', array)
            (p / 'inputs/targets').mkdir(parents=True)
            target = p / 'inputs/targets/1.npy'
            np.save(target, np.ones((2, 2), dtype=np.uint8))
            write(p / 'source_provenance.json', {})
            write(p / 'training/fold_1/split_manifest.json', {'patch_ids': {'test': [1]}, 'folds': {'train': [1,2,3], 'val': [4], 'test': [5]}})
            reference = {'best_epoch': 1, 'checkpoint_sha256': 'abc', 'metrics': {'ap': 1., 'ar': 1.}}
            write(p / 'test/fold_1/metrics.json', reference)
            write(output / 'metadata/1.json', {'patch_id': 1, 'producer_fold': 1, 'geographic_fold': 5, 'checkpoint_sha256': 'abc',
                  'source_provenance_sha256': sha(p/'source_provenance.json'),
                  'artifacts_sha256': {k: sha(output/k/'1.npy') for k in ('masks','probabilities')}})
            rows = {1: {'target_sha256': sha(target)}}
            evaluate_fold(p, p / 'report', 1, rows, reference)
            np.save(target, np.zeros((2, 2), dtype=np.uint8))
            with self.assertRaises(ValueError):
                evaluate_fold(p, p / 'report', 1, rows, reference)


if __name__ == '__main__':
    unittest.main()
