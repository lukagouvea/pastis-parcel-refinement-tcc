import copy
import json
from pathlib import Path
import tempfile
import shutil
import unittest
from unittest.mock import patch

import torch

from parcel_cascade.losses import CascadeLoss, OUTPUT_NAMES
from parcel_hrnet.engine import digest, save_json
from test_cascade_agnostic import TinyCascade
from test_mixed_producers import fixture


def set_loss(root, loss):
    settings, splits = fixture(root)
    settings['training']['loss'] = loss
    save_json(root / 'config.json', settings)
    path = root / 'source_provenance.json'
    proof = json.loads(path.read_text())
    proof['files']['config.json'] = digest(root / 'config.json')
    save_json(path, proof)
    return settings


def comparison_fixture(root):
    from scripts.run_cascade_mixed_losses import build_queue
    baseline = root / 'baseline'
    settings = set_loss(baseline, 'bce')
    for loss in ['gdl', 'bce_edge']:
        case = root / 'cases' / loss
        case.mkdir(parents=True)
        for filename in ['split_manifest.json', 'input_provenance.json', 'test_input_provenance.json']:
            shutil.copy2(baseline / filename, case / filename)
        current = copy.deepcopy(settings)
        current['training']['loss'] = loss
        save_json(case / 'config.json', current)
        proof = json.loads((baseline / 'source_provenance.json').read_text())
        proof['files']['config.json'] = digest(case / 'config.json')
        save_json(case / 'source_provenance.json', proof)
    save_json(root / 'config.json', dict(baseline=str(baseline), losses=['gdl', 'bce_edge']))
    save_json(root / 'queue.json', build_queue(root))
    files = ['config.json', 'queue.json', 'cases/gdl/source_provenance.json', 'cases/bce_edge/source_provenance.json']
    save_json(root / 'source_provenance.json', dict(files={f: digest(root / f) for f in files},
        baseline_source_sha256=digest(baseline / 'source_provenance.json')))


class MixedLossTests(unittest.TestCase):
    def test_diagnostics_use_the_selected_loss_and_exact_gradients(self):
        from parcel_mixed.producer_training import DiagnosticBCE
        for name in ['gdl', 'bce_edge']:
            with self.subTest(loss=name):
                target = torch.zeros(1, 1, 8, 8)
                target[:, :, 2:6, 2:6] = 1
                valid = torch.ones_like(target, dtype=torch.bool)
                valid[:, :, :1] = False
                a = {k: torch.full_like(target, .3, requires_grad=True) for k in OUTPUT_NAMES}
                b = {k: v.detach().clone().requires_grad_() for k, v in a.items()}
                expected, _ = CascadeLoss(name)(a, target, valid)
                actual, parts = DiagnosticBCE(name)(b, target, valid, target * 2 - 1)
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
                expected.backward()
                actual.backward()
                for key in OUTPUT_NAMES:
                    torch.testing.assert_close(a[key].grad, b[key].grad, rtol=0, atol=0)
                self.assertEqual(parts['loss'], float(actual.detach()))

    def test_training_and_validation_record_selected_loss(self):
        from parcel_mixed import producer_training as trainer
        for loss in ['gdl', 'bce_edge']:
            with self.subTest(loss=loss), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                settings = set_loss(root, loss)
                with patch('parcel_mixed.engine.build_cascade', lambda p, m, d: TinyCascade().to(d)):
                    components = trainer.components(settings['training'], 'cascade')
                    self.assertEqual(components[1].name, loss)
                    result = trainer.train(root)
                self.assertEqual(result['loss'], loss)
                self.assertEqual(trainer.verify_training(root)['loss'], loss)
                history = json.loads((root / 'training/history.json').read_text())
                for epoch in history[1:]:
                    component = 'gdl' if loss == 'gdl' else 'edge'
                    self.assertIn(component, epoch['optimization']['loss_components'])

    def test_comparison_trains_both_cases_before_any_test(self):
        from scripts.run_cascade_mixed_losses import build_queue
        root = Path('/tmp/comparison')
        queue = build_queue(root)
        names = [job['name'] for job in queue]
        for case in ['gdl', 'bce_edge']:
            self.assertLess(names.index('train_' + case), min(i for i, name in enumerate(names) if name.startswith('test_')))
            for producer in ['hrnet', 'unet2d']:
                self.assertIn('test_' + case + '_' + producer, names)
        self.assertEqual(names[-1], 'report')

    def test_preflight_rejects_a_different_loss(self):
        from scripts.run_cascade_mixed_producers import validate_preflight
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            set_loss(root, 'gdl')
            proof = dict(valid=True, source_sha256=digest(root / 'source_provenance.json'),
                finite=True, warm_start_verified=True, head_update_l1=.1,
                extra_band_updates=[.1] * 7, sources=['hrnet_oof', 'unet2d_oof', 'synthetic_strong'], loss='bce')
            with self.assertRaises(ValueError):
                validate_preflight(root, proof)

    def test_comparison_verification_rejects_modified_completed_report(self):
        from scripts.run_cascade_mixed_losses import verify
        from parcel_mixed.campaign import seal_outputs
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            comparison_fixture(root)
            save_json(root / 'summary.json', dict(status='completed'))
            (root / 'README.md').write_text('original report')
            seal_outputs(root, root, extras=['summary.json', 'README.md'])
            verify(root)
            (root / 'README.md').write_text('modified report')
            with self.assertRaises(ValueError):
                verify(root)

    def test_comparison_verification_rejects_modified_completed_training(self):
        from scripts.run_cascade_mixed_losses import verify
        from parcel_mixed import producer_training as trainer
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            comparison_fixture(root)
            case = root / 'cases/gdl'
            with patch('parcel_mixed.engine.build_cascade', lambda p, m, d: TinyCascade().to(d)):
                trainer.train(case)
            verify(root)
            result = json.loads((case / 'training/summary.json').read_text())
            result['best_epoch'] = 999
            save_json(case / 'training/summary.json', result)
            with self.assertRaises(ValueError):
                verify(root)


if __name__ == '__main__':
    unittest.main()
