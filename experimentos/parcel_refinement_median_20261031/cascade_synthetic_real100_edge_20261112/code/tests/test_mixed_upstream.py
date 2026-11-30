import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from parcel_hrnet.engine import digest, save_json
from test_cascade_agnostic import TinyCascade
from test_mixed_producers import fixture


def direct_fixture(root):
    settings, splits = fixture(root)
    c = settings['training']
    c.update(initialization='upstream', warm_start=None, loss='bce_edge')
    save_json(root / 'config.json', settings)
    proof = json.loads((root / 'source_provenance.json').read_text())
    proof['files']['config.json'] = digest(root / 'config.json')
    proof['warm_sha256'] = None
    save_json(root / 'source_provenance.json', proof)
    return c, splits


def build_original(path, mode, device):
    model = TinyCascade().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


class UpstreamInitializationTests(unittest.TestCase):
    def test_components_use_original_weights_without_a_warm_start(self):
        from parcel_mixed import producer_training as trainer
        with tempfile.TemporaryDirectory() as folder:
            c, _ = direct_fixture(Path(folder))
            with patch('parcel_mixed.engine.build_cascade', build_original):
                model, criterion, optimizer, _, _ = trainer.components(c, 'cascade')
            original = torch.load(c['initial_checkpoint'], weights_only=True)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, original[key], rtol=0, atol=0)
            self.assertEqual(criterion.name, 'bce_edge')
            self.assertEqual(len(optimizer.state), 0)
            invalid = dict(c, warm_start='/nonexistent/synthetic_weights.pth')
            with patch('parcel_mixed.engine.build_cascade', build_original):
                with self.assertRaises(ValueError):
                    trainer.components(invalid, 'cascade')

    def test_direct_preparation_does_not_consult_synthetic_training(self):
        from scripts.run_cascade_mixed_producers import initialization_settings
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            c, _ = direct_fixture(root)
            with patch('parcel_cascade.agnostic.verify_training', side_effect=AssertionError('synthetic model accessed')):
                settings, metadata = initialization_settings(dict(initialization='upstream', baseline_reference=str(root),
                    initial_checkpoint_sha256=digest(c['initial_checkpoint'])))
            self.assertIsNone(settings['warm_start'])
            self.assertEqual(settings['initial_checkpoint'], c['initial_checkpoint'])
            self.assertFalse(metadata['synthetic_pretraining_used'])
            self.assertIsNone(metadata['synthetic_epoch'])

    def test_direct_training_records_initialization_and_tests_both_producers(self):
        from parcel_mixed import producer_training as trainer
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            c, _ = direct_fixture(root)
            with patch('parcel_mixed.engine.build_cascade', build_original):
                result = trainer.train(root)
                self.assertEqual(result['initialization'], 'upstream')
                self.assertTrue(result['initialization_verified'])
                self.assertFalse(result['warm_start_verified'])
                self.assertIsNone(result['warm_start_sha256'])
                self.assertEqual(trainer.verify_training(root), result)
                for producer in ['hrnet', 'unet2d']:
                    test = trainer.test(root, producer)
                    self.assertEqual(test['patches'], 1)
                    self.assertEqual(test['checkpoint_sha256'], result['best_checkpoint_sha256'])

    def test_preflight_requires_direct_initialization_and_zero_initial_extra_bands(self):
        from scripts.run_cascade_mixed_producers import validate_preflight
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            direct_fixture(root)
            proof = dict(valid=True, finite=True, initialization='upstream', initialization_verified=True,
                         warm_start_verified=False, source_sha256=digest(root / 'source_provenance.json'),
                         loss='bce_edge', sources=['hrnet_oof', 'unet2d_oof', 'synthetic_strong'],
                         head_update_l1=.1, extra_band_updates=[.1]*7, extra_band_initial_l1=[0.]*7)
            validate_preflight(root, proof)
            for change in [dict(initialization='synthetic', warm_start_verified=True), dict(extra_band_initial_l1=[.1]*7)]:
                with self.assertRaises(ValueError):
                    validate_preflight(root, {**proof, **change})

    def test_direct_cpu_resume_restores_original_run(self):
        from parcel_mixed import producer_training as trainer
        with tempfile.TemporaryDirectory() as folder:
            roots = [Path(folder)/name for name in ['direct', 'resume']]
            for root in roots:
                direct_fixture(root)
            original = trainer.optimize_epoch
            calls = 0
            def interrupted(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError('interrupted')
                return original(*args, **kwargs)
            with patch('parcel_mixed.engine.build_cascade', build_original):
                trainer.train(roots[0])
                with patch.object(trainer, 'optimize_epoch', interrupted):
                    with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                        trainer.train(roots[1])
                trainer.train(roots[1])
            a, b = [torch.load(root/'training/last_checkpoint.pt', weights_only=False) for root in roots]
            for key, value in a['model'].items():
                torch.testing.assert_close(value, b['model'][key], rtol=0, atol=0)
            self.assertEqual(a['scheduler'], b['scheduler'])
            self.assertEqual(a['scaler'], b['scaler'])
            for pid, state in a['optimizer']['state'].items():
                for key, value in state.items():
                    torch.testing.assert_close(value, b['optimizer']['state'][pid][key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
