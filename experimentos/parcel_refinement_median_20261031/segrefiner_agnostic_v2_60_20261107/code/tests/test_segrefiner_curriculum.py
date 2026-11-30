import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from parcel_segrefiner.curriculum import SyntheticCoarseDataset, corrupt_mask, stage_configs, prepare_handoff
from parcel_segrefiner.data import SegRefinerDataset
from parcel_segrefiner.training import dataset_for, validate_config, test as evaluate_test


ROOT = Path(__file__).resolve().parents[1]


class CorruptionTests(unittest.TestCase):
    def test_corruptions_preserve_shape_validity_and_targets(self):
        target = np.zeros((32, 32), bool)
        target[8:24, 8:24] = True
        valid = np.ones_like(target)
        valid[:, 15:17] = False
        before = target.copy()
        for operation in ('erode', 'dilate', 'shift', 'holes', 'blobs', 'resample', 'elastic'):
            with self.subTest(operation=operation):
                result = corrupt_mask(target, valid, np.random.default_rng(3), operation=operation)
                self.assertEqual(result.shape, (32, 32))
                self.assertEqual(result.dtype, np.bool_)
                self.assertFalse(result[~valid].any())
                self.assertTrue(np.any(result != (target & valid)))
        np.testing.assert_array_equal(target, before)

    def test_void_labels_cannot_influence_synthetic_masks(self):
        valid = np.ones((32, 32), bool)
        valid[8:24, 8:24] = False
        for operation in ('erode', 'dilate', 'shift', 'holes', 'blobs', 'resample', 'elastic'):
            a = corrupt_mask(np.zeros_like(valid), valid, np.random.default_rng(7), operation)
            b = corrupt_mask(~valid, valid, np.random.default_rng(7), operation)
            np.testing.assert_array_equal(a, b)
        self.assertFalse(corrupt_mask(~valid, np.zeros_like(valid), np.random.default_rng(7)).any())


class SyntheticDatasetTests(unittest.TestCase):
    def fixture(self, root):
        for name in ('inputs/images', 'inputs/targets', 'coarse/official_out_of_fold/masks', 'coarse/official_out_of_fold/probabilities'):
            (root / name).mkdir(parents=True)
        target = np.zeros((32, 32), np.uint8)
        target[8:24, 8:24] = 1
        target[:2] = 19
        np.save(root / 'inputs/images/7.npy', np.arange(10*32*32, dtype=np.float32).reshape(10, 32, 32))
        np.save(root / 'inputs/targets/7.npy', target)
        np.save(root / 'coarse/official_out_of_fold/masks/7.npy', np.zeros((32, 32), np.uint8))
        np.save(root / 'coarse/official_out_of_fold/probabilities/7.npy', np.zeros((3, 32, 32), np.float32))
        return SegRefinerDataset(root, [dict(patch_id=7, fold=1, dates=[20180101])], model_size=64)

    def test_more_exposure_and_reproducibility_across_access_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            base = self.fixture(Path(folder))
            data = SyntheticCoarseDataset(base, repeats=8, seed=42, identity_probability=0)
            self.assertEqual(len(data), 8)
            initial = [data.native(i)['coarse_mask'].clone() for i in range(8)]
            self.assertGreater(len({v.numpy().tobytes() for v in initial}), 1)
            data.set_epoch(2)
            second = [data.native(i)['coarse_mask'].clone() for i in range(8)]
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(initial, second)))
            resumed = SyntheticCoarseDataset(base, repeats=8, seed=42, identity_probability=0)
            resumed.set_epoch(2)
            for i in reversed(range(8)):
                torch.testing.assert_close(second[i], resumed.native(i)['coarse_mask'])
            self.assertEqual(data[0]['image'].shape, (3, 64, 64))

    def test_identity_uses_gt_instead_of_real_oof_and_rejects_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            base = self.fixture(Path(folder))
            data = SyntheticCoarseDataset(base, repeats=1, seed=42, identity_probability=1)
            sample = data.native(0)
            self.assertEqual(int(sample['coarse_mask'].sum()), 256)
            torch.testing.assert_close(sample['coarse_mask'], sample['target'])
            self.assertFalse(sample['coarse_mask'][~sample['valid_mask']].any())
            base.rows[0]['fold'] = 4
            with self.assertRaises(ValueError):
                SyntheticCoarseDataset(base, repeats=1, seed=42)

    def test_trainer_uses_synthetic_only_for_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = self.fixture(root / 'cache')
            (root / 'split_manifest.json').write_text(json.dumps(dict(rows=dict(train=base.rows, val=[{**base.rows[0], 'fold':4}], test=[]))))
            config = json.loads((ROOT / 'configs/segrefiner_hrnet.json').read_text())
            config.update(coarse_run=str(root / 'cache'), training_source='synthetic', synthetic_repeats=8, synthetic_identity_probability=.1)
            self.assertIsInstance(dataset_for(root, config, 'train', True), SyntheticCoarseDataset)
            self.assertIsInstance(dataset_for(root, config, 'train'), SegRefinerDataset)
            self.assertIsInstance(dataset_for(root, config, 'val'), SegRefinerDataset)
            defaults = {k:v for k,v in config.items() if k not in ('synthetic_repeats','synthetic_identity_probability')}
            validate_config(defaults)
            self.assertEqual(len(dataset_for(root, defaults, 'train', True)), 8)
            for field, value in [('training_source','unknown'), ('synthetic_repeats',0), ('synthetic_identity_probability',1.1)]:
                with self.subTest(field=field), self.assertRaises(ValueError):
                    validate_config({**config, field:value})


class HandoffTests(unittest.TestCase):
    def settings(self):
        return dict(base_config=json.loads((ROOT / 'configs/segrefiner_hrnet.json').read_text()),
                    synthetic_epochs=5, synthetic_repeats=8, synthetic_identity_probability=.1, finetune_epochs=30)

    def test_handoff_requires_completed_selection_and_uses_best_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pre, fine = stage_configs(root, self.settings())
            self.assertEqual(pre['training_source'], 'synthetic')
            self.assertEqual(fine['training_source'], 'oof')
            self.assertEqual(fine['initial_checkpoint'], str(root / 'synthetic/best_model.pth'))
            (root / 'synthetic').mkdir()
            torch.save({'denoise_model.weight':torch.tensor([2.])}, root / 'synthetic/best_model.pth')
            torch.save({'denoise_model.weight':torch.tensor([9.])}, root / 'synthetic/last_checkpoint.pt')
            with self.assertRaises(ValueError):
                prepare_handoff(root, self.settings())
            (root / 'synthetic/training_summary.json').write_text(json.dumps(dict(best_epoch=3, best_score=.7)))
            provenance = prepare_handoff(root, self.settings())
            self.assertEqual(provenance['selected_epoch'], 3)
            self.assertEqual(provenance['optimizer_transferred'], False)
            loaded = torch.load(fine['initial_checkpoint'], weights_only=True)
            torch.testing.assert_close(loaded['denoise_model.weight'], torch.tensor([2.]))
            torch.save({'denoise_model.weight':torch.tensor([4.])}, root / 'synthetic/best_model.pth')
            with self.assertRaises(ValueError):
                prepare_handoff(root, self.settings())

    def test_invalid_stage_budget_rejected(self):
        for field, value in [('synthetic_epochs',0), ('synthetic_repeats',1.5), ('finetune_epochs',0)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                stage_configs(Path('/tmp/curriculum'), {**self.settings(), field:value})

    def test_reserved_test_fold_cannot_be_used_for_selection(self):
        settings = self.settings()
        settings['base_config']['splits'] = dict(train=[1,2,3], val=[5], test=[4])
        with self.assertRaises(ValueError):
            stage_configs(Path('/tmp/curriculum'), settings)

    def test_synthetic_stage_cannot_evaluate_test_fold(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'training_summary.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'OOF'):
                evaluate_test(root, {'training_source':'synthetic'})


class CampaignTests(unittest.TestCase):
    def cache(self, root):
        from parcel_hrnet.engine import digest, save_json

        cache = root / 'cache'
        for name in ('inputs/images', 'inputs/targets', 'coarse/official_out_of_fold/masks',
                     'coarse/official_out_of_fold/probabilities', 'coarse/official_out_of_fold/metadata'):
            (cache / name).mkdir(parents=True)
        save_json(cache / 'source_provenance.json', {'fixture':True})
        source_hash = digest(cache / 'source_provenance.json')
        rows = []
        for fold in range(1, 6):
            artifacts = {}
            for path, array in [
                (f'inputs/images/{fold}.npy', np.zeros((10,128,128), np.float32)),
                (f'inputs/targets/{fold}.npy', np.zeros((128,128), np.uint8)),
                (f'coarse/official_out_of_fold/masks/{fold}.npy', np.zeros((128,128), np.uint8)),
                (f'coarse/official_out_of_fold/probabilities/{fold}.npy', np.zeros((3,128,128), np.float32))]:
                np.save(cache / path, array)
                artifacts[path] = digest(cache / path)
            rows.append(dict(patch_id=fold, fold=fold, dates=[20180101], image_sha256=artifacts[f'inputs/images/{fold}.npy'],
                             target_sha256=artifacts[f'inputs/targets/{fold}.npy']))
            save_json(cache / f'coarse/official_out_of_fold/metadata/{fold}.json', dict(
                patch_id=fold, geographic_fold=fold, folds=dict(train=[f for f in range(1,6) if f!=fold], val=[], test=[fold]),
                timestamp_index=0, source_provenance_sha256=source_hash,
                artifacts_sha256={kind:artifacts[f'coarse/official_out_of_fold/{kind}/{fold}.npy'] for kind in ('masks','probabilities')}))
        save_json(cache / 'inputs/manifest.json', dict(rows=rows))
        save_json(cache / 'input_provenance.json', dict(manifest_sha256=digest(cache / 'inputs/manifest.json')))
        save_json(cache / 'coarse/provenance_audit.json', dict(valid=True, patches=5))
        save_json(cache / 'queue_status.json', dict(status='completed'))
        initial = root / 'initial.pth'
        torch.save({'denoise_model.weight':torch.zeros(1)}, initial)
        settings = HandoffTests().settings()
        settings['base_config'].update(coarse_run=str(cache), initial_checkpoint=str(initial))
        return settings

    def test_prepare_freezes_pipeline_and_detects_changed_code_and_config(self):
        from scripts.run_segrefiner_curriculum import prepare, verify

        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder)
            settings = self.cache(parent)
            root = parent / 'campaign'
            prepare(root, settings)
            verify(root)
            queue = json.loads((root / 'queue.json').read_text())
            self.assertEqual([stage['name'] for stage in queue], ['synthetic_pretraining','prepare_oof_finetuning','oof_finetuning_and_test'])
            manifest = json.loads((root / 'synthetic/split_manifest.json').read_text())
            self.assertEqual(manifest['used_counts'], {'train':3,'val':1,'test':1})
            self.assertFalse((root / 'oof').exists())
            prepare(root, settings)
            with self.assertRaises(ValueError):
                prepare(root, {**settings, 'synthetic_epochs':6})
            frozen = root / 'synthetic/code/parcel_segrefiner/curriculum.py'
            frozen.write_text(frozen.read_text() + '\n# changed\n')
            with self.assertRaises(ValueError):
                verify(root)

    def test_resume_verifies_final_stage_sources(self):
        from scripts.run_segrefiner_curriculum import prepare, verify, handoff

        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder)
            settings = self.cache(parent)
            root = parent / 'campaign'
            prepare(root, settings)
            torch.save({'denoise_model.weight':torch.ones(1)}, root / 'synthetic/best_model.pth')
            (root / 'synthetic/training_summary.json').write_text(json.dumps(dict(best_epoch=1)))
            handoff(root)
            verify(root)
            frozen = root / 'oof/code/parcel_segrefiner/curriculum.py'
            frozen.write_text(frozen.read_text() + '\n# changed\n')
            with self.assertRaises(ValueError):
                verify(root)


if __name__ == '__main__':
    unittest.main()
