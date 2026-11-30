"""Contracts for producer-free Cascade training and common-checkpoint transfer."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from parcel_hrnet.engine import digest, save_json
from parcel_cascade.losses import OUTPUT_NAMES
from parcel_cascade.data import CascadeDataset
from parcel_segrefiner.synthetic_v2 import policy
from parcel_segrefiner.synthetic_v2_data import _sample, prepare_banks


class TinyCascade(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.BatchNorm2d(11)
        self.conv = torch.nn.Conv2d(11, 1, 3, padding=1)
    def forward(self, image, coarse):
        value = self.conv(self.norm(torch.cat((image, coarse), 1)))
        return {key: value for key in OUTPUT_NAMES}


def fixture(root):
    root.mkdir(parents=True, exist_ok=True)
    cache = root/'cache'
    for kind in ('images', 'targets'):
        (cache/'inputs'/kind).mkdir(parents=True)
    save_json(cache/'inputs/manifest.json', dict(temporal_mode='median'))
    rows = []
    for pid, fold in [(1, 1), (2, 2), (3, 4), (5, 5)]:
        target = np.zeros((32, 32), np.uint8)
        target[7:25, 7:25] = 1
        target[:2] = 19
        image = np.random.default_rng(pid).normal(size=(10, 32, 32)).astype(np.float32)
        np.save(cache/f'inputs/images/{pid}.npy', image)
        np.save(cache/f'inputs/targets/{pid}.npy', target)
        rows.append(dict(patch_id=pid, fold=fold, dates=[20180101]))
    torch.manual_seed(11)
    initial = root/'initial.pth'
    torch.save(TinyCascade().state_dict(), initial)
    c = dict(coarse_run=str(cache), initial_checkpoint=str(initial), image_channels=10,
             model_size=256, pad_width=20, temporal_mode='median', synthetic_repeats=4,
             synthetic_generator='model_agnostic_v2', synthetic_policy=policy(),
             synthetic_identity_probability=.05, seed=42, epochs=2, early_stopping=False,
             device='cpu', amp=False, batch_size=2, cpu_threads=1, learning_rate=.001,
             weight_decay=.0001, grad_clip=1., min_delta=1e-4,
             boundary_tolerance_pixels=2, tensorboard_images=0)
    splits = dict(train=rows[:2], val=rows[2:3], test=rows[3:])
    settings = dict(base_config=c, selection_metric='mean_iou_boundary_iou', validation_seed=1729,
                    stress_seed=1733, validation_identity_probability=.05,
                    test_references={})
    save_json(root/'config.json', settings)
    save_json(root/'split_manifest.json', splits)
    prepare_banks(root)
    files = {f'inputs/{kind}/{r["patch_id"]}.npy': digest(cache/f'inputs/{kind}/{r["patch_id"]}.npy')
             for r in splits['train']+splits['val'] for kind in ('images', 'targets')}
    save_json(root/'input_provenance.json', dict(files=files, producer_predictions_accessed=False))
    files = {f'inputs/{kind}/5.npy': digest(cache/f'inputs/{kind}/5.npy') for kind in ('images', 'targets')}
    save_json(root/'test_data_provenance.json', dict(files=files))
    seal = {str(p.relative_to(root)): digest(p) for folder in ('validation_bank', 'stress_bank')
            for p in (root/folder).rglob('*') if p.is_file()}
    for name in ('config.json', 'split_manifest.json', 'input_provenance.json', 'test_data_provenance.json'):
        seal[name] = digest(root/name)
    save_json(root/'source_provenance.json', dict(files=seal, initial_checkpoint_sha256=digest(initial)))
    return c, splits


class SyntheticDataTests(unittest.TestCase):
    def test_masks_match_v2_and_epochs_regenerate_without_any_real_coarse(self):
        from parcel_cascade.agnostic import SyntheticCascadeDataset
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            c, splits = fixture(root)
            data = SyntheticCascadeDataset(c['coarse_run'], splits['train'])
            base = CascadeDataset(c['coarse_run'], splits['train'], '10bands', load_coarse=False)
            data.set_epoch(3)
            self.assertEqual(len(data), 8)
            masks = []
            for i in range(8):
                expected = _sample(base.native(i//4), 42, 3, i%4, 'train')
                got = data.native(i)
                torch.testing.assert_close(got['coarse_mask'], expected['coarse_mask'], rtol=0, atol=0)
                self.assertFalse(got['coarse_mask'][~got['valid_mask']].any())
                masks.append(got['coarse_mask'].numpy().tobytes())
            self.assertEqual(data[0]['image'].shape, (10, 32, 32))
            self.assertTrue(set(data[0]['coarse_mask'].unique().tolist()) <= {-1., 1.})
            data.set_epoch(4)
            self.assertTrue(any(masks[i] != data.native(i)['coarse_mask'].numpy().tobytes() for i in range(8)))
            with self.assertRaises(ValueError): SyntheticCascadeDataset(c['coarse_run'], splits['test'])
            with self.assertRaises(IndexError): data.native(8)

    def test_fixed_bank_uses_cascade_normalization_and_rejects_tampering(self):
        from parcel_cascade.agnostic import FixedSyntheticCascade
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            c, splits = fixture(root)
            data = FixedSyntheticCascade(root)
            a, b = data.native(0), data.native(0)
            expected = CascadeDataset(c['coarse_run'], splits['val'], '10bands', load_coarse=False).native(0)
            torch.testing.assert_close(a['model_image'], expected['model_image'], rtol=0, atol=0)
            torch.testing.assert_close(a['coarse_mask'], b['coarse_mask'], rtol=0, atol=0)
            self.assertEqual(a['metadata']['coarse_source'], 'synthetic')
            with self.assertRaises(ValueError): data.set_epoch(1)
            np.save(root/'validation_bank/masks/3.npy', np.ones((32, 32), np.uint8))
            with self.assertRaises(ValueError): FixedSyntheticCascade(root)


class TrainerTests(unittest.TestCase):
    def test_exact_resume_and_synthetic_selection_are_sealed(self):
        from parcel_cascade import agnostic as a
        with tempfile.TemporaryDirectory() as folder:
            direct, resume = [Path(folder)/name for name in ('direct', 'resume')]
            fixture(direct); fixture(resume)
            real = a.train_epoch
            calls = 0
            def interrupted(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2: raise RuntimeError('interrupted epoch2')
                return real(*args, **kwargs)
            with patch.object(a, 'build_model', lambda path, mode, device: TinyCascade().to(device)):
                result = a.train(direct)
                with patch.object(a, 'train_epoch', interrupted):
                    with self.assertRaisesRegex(RuntimeError, 'interrupted'): a.train(resume)
                a.train(resume)
            x = torch.load(direct/'training/last_checkpoint.pt', weights_only=False)
            y = torch.load(resume/'training/last_checkpoint.pt', weights_only=False)
            self.assertEqual(x['epoch'], 2)
            self.assertEqual(x['step'], 8)
            for key, v in x['model'].items(): torch.testing.assert_close(v, y['model'][key], rtol=0, atol=0)
            self.assertEqual(x['scheduler'], y['scheduler'])
            self.assertEqual(x['scaler'], y['scaler'])
            for key in ('torch', 'loader'): torch.testing.assert_close(x['rng'][key], y['rng'][key], rtol=0, atol=0)
            for param, state in x['optimizer']['state'].items():
                for key, v in state.items(): torch.testing.assert_close(v, y['optimizer']['state'][param][key], rtol=0, atol=0)
            self.assertEqual([r['score'] for r in x['history']], [r['score'] for r in y['history']])
            self.assertEqual(result['training_samples_per_epoch'], 8)
            self.assertFalse(result['test_evaluated'])
            self.assertEqual(a.verify_training(direct), result)
            (direct/'training/best_model.pth').write_bytes(b'changed')
            with self.assertRaises(ValueError): a.verify_training(direct)

    def test_evaluation_is_blocked_before_training_without_touching_test_reference(self):
        from scripts.run_cascade_agnostic import evaluate_producer
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); fixture(root)
            with patch('scripts.run_cascade_agnostic.audit_test_reference', side_effect=AssertionError('test touched')):
                with self.assertRaisesRegex(ValueError, 'completed|Completed'): evaluate_producer(root, 'HRNet')

    def test_both_tests_use_the_same_checkpoint_and_seal_exports(self):
        from parcel_cascade import agnostic as a
        from scripts import run_cascade_agnostic as runner
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); c, _ = fixture(root)
            cache = Path(c['coarse_run']); target = np.load(cache/'inputs/targets/5.npy')
            mask = (target == 1).astype(np.uint8)
            for kind, array in [('masks', mask), ('probabilities', np.stack((1-mask, mask, np.zeros_like(mask))).astype(np.float32))]:
                p = cache/f'coarse/official_out_of_fold/{kind}/5.npy'; p.parent.mkdir(parents=True); np.save(p, array)
            proof = dict(files={f'coarse/official_out_of_fold/{kind}/5.npy': digest(cache/f'coarse/official_out_of_fold/{kind}/5.npy') for kind in ('masks', 'probabilities')})
            with patch.object(a, 'build_model', lambda path, mode, device: TinyCascade().to(device)):
                training = a.train(root)
                with patch.object(runner, 'audit_test_reference', return_value=(cache, proof)):
                    hr = runner.evaluate_producer(root, 'HRNet')
                    unet = runner.evaluate_producer(root, 'U-Net2D')
                    runner.summarize(root)
                    self.assertEqual(hr['checkpoint_sha256'], unet['checkpoint_sha256'])
                    self.assertEqual(hr['checkpoint_sha256'], training['best_checkpoint_sha256'])
                    runner.verify_evaluation(root, 'HRNet')
                    path = root/'test/hrnet/evaluation/masks/5.npy'
                    path.write_bytes(b'changed')
                    with self.assertRaises(ValueError): runner.verify_evaluation(root, 'HRNet')


if __name__ == '__main__': unittest.main()
