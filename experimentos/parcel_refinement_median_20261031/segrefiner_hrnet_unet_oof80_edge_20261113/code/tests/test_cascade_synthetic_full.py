import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import torch

from parcel_cascade import engine
from parcel_cascade.synthetic import synthetic_candidates, verify_completed
from parcel_cascade.synthetic import BalancedCoarseDataset
from parcel_hrnet.engine import digest
import test_cascade_synthetic as pilot_tests


class FullSyntheticTests(unittest.TestCase):
    def prepare(self, root):
        candidate = pilot_tests.SyntheticTrainingTests().prepare(root, 'rgb', 4)
        settings = json.loads((root/'config.json').read_text())
        settings['full_epochs'] = 2
        (root/'config.json').write_text(json.dumps(settings))
        splits = json.loads((root/'split_manifest.json').read_text())
        splits['test'] = [dict(splits['val_full'][0], patch_id=4, fold=5)]
        (root/'split_manifest.json').write_text(json.dumps(splits))
        (root/'selection.json').write_text(json.dumps(dict(winners=[candidate])))
        files = {}
        cache = Path(settings['coarse_run'])
        for folder in ('inputs/images', 'inputs/targets', 'coarse/official_out_of_fold/masks',
                       'coarse/official_out_of_fold/probabilities'):
            files[folder+'/4.npy'] = digest(cache/folder/'3.npy')
        (root/'test_input_provenance.json').write_text(json.dumps(dict(files=files)))
        return candidate, settings, files

    def test_full_training_seals_all_validation_and_defers_test_arrays(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            candidate, settings, files = self.prepare(root)
            with patch.object(engine, 'build_model', lambda checkpoint, mode, device: pilot_tests.SmallCascade().to(device)):
                result = engine.train_candidate(root, candidate, full=True)
                run = root/'full'/candidate['name']
                self.assertTrue(result['full_training'])
                self.assertEqual(result['completed_epoch'], 2)
                self.assertEqual(result['training_samples_per_epoch'], 8)
                self.assertFalse(result['test_evaluated'])
                self.assertFalse((run/'test').exists())
                self.assertTrue((run/'validation_epochs/epoch_02/metrics.json').exists())
                verify_completed(run, result)
                with self.assertRaises(FileNotFoundError): engine.final_test(root, candidate)
                cache = Path(settings['coarse_run'])
                for relative in files:
                    shutil.copyfile(cache/relative.replace('/4.npy', '/3.npy'), cache/relative)
                metrics = engine.final_test(root, candidate)
                self.assertEqual(metrics['patches'], 1)
                self.assertEqual(engine.final_test(root, candidate), metrics)
                from scripts.run_cascade_synthetic_full import finalize_test
                report = finalize_test(root)
                self.assertTrue(report['test_evaluated'])
                self.assertEqual(report['test']['metrics']['patches'], 1)
                self.assertAlmostEqual(report['test']['ap50_hrnet'],
                                       metrics['confidence_diagnostics']['refined_mask_coarse_score_ap50'])
                changed = json.loads((run/'test/metrics.json').read_text())
                changed['refined']['iou'] = .99
                (run/'test/metrics.json').write_text(json.dumps(changed))
                with self.assertRaises(ValueError): engine.final_test(root, candidate)
                with self.assertRaises(ValueError): finalize_test(root)
                (run/'best_model.pth').write_bytes(b'changed')
                with self.assertRaises(ValueError): engine.final_test(root, candidate)

    def test_full_training_rejects_a_candidate_outside_frozen_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            candidate, settings, _ = self.prepare(root)
            other = next(c for c in synthetic_candidates(settings) if c['name']=='rgb_synthetic_1')
            with self.assertRaisesRegex(ValueError, 'selected'):
                engine.train_candidate(root, other, full=True)

    def test_interrupted_full_training_resumes_exactly(self):
        with tempfile.TemporaryDirectory() as folder:
            roots = [Path(folder)/name for name in ('direct', 'resume')]
            for root in roots: root.mkdir()
            candidate, _, _ = self.prepare(roots[0])
            self.prepare(roots[1])
            real = engine.train_epoch
            calls = 0
            def interrupted(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2: raise RuntimeError('interrupted full training')
                return real(*args, **kwargs)
            with patch.object(engine, 'build_model', lambda checkpoint, mode, device: pilot_tests.SmallCascade().to(device)):
                engine.train_candidate(roots[0], candidate, full=True)
                with patch.object(engine, 'train_epoch', interrupted):
                    with self.assertRaisesRegex(RuntimeError, 'interrupted full'):
                        engine.train_candidate(roots[1], candidate, full=True)
                engine.train_candidate(roots[1], candidate, full=True)
            states = [torch.load(root/'full'/candidate['name']/'last_checkpoint.pt', weights_only=False) for root in roots]
            self.assertEqual(states[0]['step'], 8)
            for key, value in states[0]['model'].items():
                torch.testing.assert_close(value, states[1]['model'][key], rtol=0, atol=0)

    def test_synthetic_training_does_not_read_real_oof_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, settings, _ = self.prepare(root)
            splits = json.loads((root/'split_manifest.json').read_text())
            cache = Path(settings['coarse_run'])
            shutil.rmtree(cache/'coarse')
            data = BalancedCoarseDataset(cache, splits['train'], 'rgb', 4, 16)
            self.assertEqual(data[0]['image'].shape, (3,32,32))

    def test_validation_uses_separate_strict_split_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            candidate, settings, _ = self.prepare(root)
            strict = root/'strict'
            strict.mkdir()
            settings['validation_coarse_run'] = str(strict)
            (root/'config.json').write_text(json.dumps(settings))
            with patch.object(engine, 'build_model', lambda checkpoint, mode, device: pilot_tests.SmallCascade().to(device)):
                with self.assertRaisesRegex(FileNotFoundError, 'strict/coarse'):
                    engine.train_candidate(root, candidate, full=True)


class FullPreparationTests(unittest.TestCase):
    def test_initial_weights_must_match_the_screening_campaign(self):
        from scripts.run_cascade_synthetic_full import validate_initial_checkpoint
        from scripts.run_cascade_synthetic_counts import save_json
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weight = root/'initial.pth'
            weight.write_bytes(b'original')
            save_json(root/'config.json', dict(initial_checkpoint=str(weight)))
            save_json(root/'source_provenance.json', dict(initial_checkpoint_sha256=digest(weight)))
            validate_initial_checkpoint(root)
            weight.write_bytes(b'changed')
            with self.assertRaises(ValueError): validate_initial_checkpoint(root)

    def test_full_split_guards_duplicates_overlap_and_wrong_folds(self):
        from scripts.run_cascade_synthetic_full import validate_full_splits
        good = dict(train=[dict(patch_id=1, fold=1)], val_full=[dict(patch_id=2, fold=4)],
                    val_subset=[dict(patch_id=2, fold=4)], test=[dict(patch_id=3, fold=5)])
        validate_full_splits(good)
        for key, rows in [('train', [dict(patch_id=1, fold=5)]),
                          ('test', [dict(patch_id=2, fold=5)]),
                          ('val_full', [dict(patch_id=2, fold=4)]*2), ('train', [])]:
            with self.subTest(key=key, rows=rows), self.assertRaises(ValueError):
                validate_full_splits({**good, key:rows})

    def test_winner_comes_from_completed_audited_full_validation(self):
        from scripts.run_cascade_synthetic_full import select_source_winner
        from scripts.run_cascade_synthetic_counts import save_json
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            settings = dict(inputs=['rgb','10bands'], coarse_counts=[4], exposures_per_patch=16,
                            include_oof_control=False)
            save_json(root/'config.json', settings)
            save_json(root/'controller_status.json', dict(status='completed'))
            save_json(root/'summary.json', dict(partial=False, test_evaluated=False))
            for candidate in synthetic_candidates(settings):
                save_json(root/'trials'/candidate['name']/'summary.json', dict(**candidate,
                          full_training=False, test_evaluated=False,
                          full_ap50_hrnet=.35 if candidate['input']=='rgb' else .34))
            with patch('parcel_cascade.synthetic.verify_completed') as audit:
                candidate, _ = select_source_winner(root, 4)
                self.assertEqual(candidate['name'], 'rgb_synthetic_4')
                self.assertEqual(audit.call_count, 2)
                with self.assertRaises(ValueError): select_source_winner(root, 8)
                save_json(root/'controller_status.json', dict(status='running'))
                with self.assertRaises(ValueError): select_source_winner(root, 4)


if __name__ == '__main__': unittest.main()
