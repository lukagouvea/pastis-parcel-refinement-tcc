import json
from pathlib import Path
import tempfile
import shutil
import unittest
from unittest.mock import patch

import torch

import test_segrefiner_synthetic_search as pilot_tests
from parcel_segrefiner import synthetic_search as search
from parcel_hrnet.engine import digest


class FullTrainingTests(unittest.TestCase):
    def prepare(self, root, epochs=2, patience=6):
        name = pilot_tests.TrainingResumeTests().prepare(root, 'adamw', 10)
        settings = json.loads((root/'search_config.json').read_text())
        settings.update(full_epochs=epochs, full_synthetic_repeats=4, full_patience=patience)
        (root/'search_config.json').write_text(json.dumps(settings))
        candidate = search.search_candidates(settings)[0]
        (root/'selection.json').write_text(json.dumps(dict(winners=[candidate])))
        splits = json.loads((root/'split_manifest.json').read_text())
        splits['test'] = [dict(patch_id=5, fold=5, dates=[20180101])]
        (root/'split_manifest.json').write_text(json.dumps(splits))
        # Prove synthetic training needs no OOF train inputs, and no fold5 files exist.
        for pid in (1,2):
            for kind in ('masks','probabilities'):
                (Path(settings['base_config']['coarse_run'])/f'coarse/official_out_of_fold/{kind}/{pid}.npy').unlink()
        cache=Path(settings['base_config']['coarse_run'])
        files={folder+'/5.npy':digest(cache/folder/'3.npy') for folder in
               ('inputs/images','inputs/targets','coarse/official_out_of_fold/masks','coarse/official_out_of_fold/probabilities')}
        (root/'test_input_provenance.json').write_text(json.dumps(dict(files=files)))
        return name

    def test_full_four_masks_full_validation_and_no_test_access(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder);name = self.prepare(root)
            with patch.object(search, 'SegRefinerLR', pilot_tests.TinyRefiner):
                result = search.run_trial(root, name, full=True)
            self.assertTrue(result['full_training'])
            self.assertEqual(result['completed_epoch'], 2)
            self.assertEqual(result['training_samples_per_epoch'], 8)
            self.assertEqual(result['validation_subset_patches'], result['validation_full_patches'])
            run = root/'full'/name
            self.assertTrue((run/'validation_epochs/epoch_02').exists())
            self.assertFalse((run/'test').exists())
            search.verify_trial_outputs(run, result)
            from scripts.run_segrefiner_synthetic_full import test_selected
            with self.assertRaises(FileNotFoundError): test_selected(root)
            settings=json.loads((root/'search_config.json').read_text());cache=Path(settings['base_config']['coarse_run'])
            for relative in json.loads((root/'test_input_provenance.json').read_text())['files']:
                shutil.copyfile(cache/relative.replace('/5.npy','/3.npy'),cache/relative)
            with patch.object(search,'SegRefinerLR',pilot_tests.TinyRefiner):
                report=test_selected(root)
            self.assertTrue(report['test_evaluated']);self.assertEqual(report['test']['metrics']['patches'],1)
            self.assertEqual(test_selected(root),report)
            (root/'summary.json').unlink();(root/'completion.json').unlink()
            restored=test_selected(root)
            self.assertEqual(restored['test'],report['test'])
            metrics=json.loads((run/'test/metrics.json').read_text());metrics['refined']['iou']=.99
            (run/'test/metrics.json').write_text(json.dumps(metrics))
            with self.assertRaises(ValueError): test_selected(root)

    def test_full_resume_is_exact_and_patience_survives_interruption(self):
        with tempfile.TemporaryDirectory() as folder:
            roots = [Path(folder)/key for key in ('direct','resume')]
            for root in roots:
                root.mkdir();name = self.prepare(root, epochs=5, patience=2)
                settings = json.loads((root/'search_config.json').read_text())
                settings['base_config']['min_delta'] = 1.
                (root/'search_config.json').write_text(json.dumps(settings))
            real = search.train_epoch
            def interrupted(*args, **kwargs):
                if args[6]==2: raise RuntimeError('interrupted full epoch')
                return real(*args, **kwargs)
            with patch.object(search,'SegRefinerLR',pilot_tests.TinyRefiner):
                a = search.run_trial(roots[0],name,full=True)
                with patch.object(search,'train_epoch',interrupted):
                    with self.assertRaisesRegex(RuntimeError,'interrupted full'):
                        search.run_trial(roots[1],name,full=True)
                b = search.run_trial(roots[1],name,full=True)
            self.assertEqual(a['completed_epoch'],2);self.assertEqual(b['completed_epoch'],2)
            states = [torch.load(root/'full'/name/'last_checkpoint.pt',weights_only=False) for root in roots]
            self.assertEqual(states[0]['global_step'],16)
            for key,value in states[0]['model'].items():
                torch.testing.assert_close(value,states[1]['model'][key],rtol=0,atol=0)

    def test_full_mode_requires_frozen_winner(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder);name = self.prepare(root)
            (root/'selection.json').write_text(json.dumps(dict(winners=[])))
            with self.assertRaisesRegex(ValueError,'selected'):
                search.run_trial(root,name,full=True)

    def test_gpu_certificate_rejects_nonfinite_loss_or_parameter_updates(self):
        from scripts.run_segrefiner_synthetic_full import require_preflight
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.prepare(root)
            settings=json.loads((root/'search_config.json').read_text());candidate,=json.loads((root/'selection.json').read_text())['winners']
            c=search.full_trial_config(settings,candidate)
            proof=dict(valid=True,finite=True,candidate=candidate,config=c,
                       source_provenance_sha256=digest(root/'source_provenance.json'),
                       initial_checkpoint_sha256=digest(c['initial_checkpoint']),parameter_update_l1=.1,
                       extra_band_updates=[.1]*7,original_buffers_unchanged=True,validation_patches=1)
            (root/'gpu_preflight.json').write_text(json.dumps(proof));require_preflight(root)
            for key,value in [('finite',False),('parameter_update_l1',float('nan')),('extra_band_updates',[0.]*7)]:
                with self.subTest(key=key):
                    (root/'gpu_preflight.json').write_text(json.dumps({**proof,key:value}))
                    with self.assertRaises(ValueError):require_preflight(root)


if __name__=='__main__': unittest.main()
