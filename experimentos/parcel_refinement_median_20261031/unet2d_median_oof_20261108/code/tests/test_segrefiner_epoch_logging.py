import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import test_segrefiner_synthetic_v2_data as fixtures
from test_segrefiner_synthetic_search import TinyRefiner
from parcel_hrnet.engine import save_json,digest
from parcel_segrefiner import agnostic as a
from parcel_segrefiner.legacy_optimization import DenoisingLoss
from parcel_segrefiner.epoch_logging import (logging_policy,prepare_train_monitor,
    training_monitor_dataset,evaluate_monitor,EpochCurves,validate_cases)


def scalar_snapshot(path):
    # Release TensorBoard readers before TemporaryDirectory removes files on NTFS/FUSE.
    import gc
    reader=EventAccumulator(str(path)).Reload()
    result={tag:list(reader.Scalars(tag)) for tag in reader.Tags()['scalars']}
    del reader
    gc.collect()
    return result


class EpochLoggingTests(unittest.TestCase):
    def fixture(self,root):
        config,splits=fixtures.SyntheticV2IntegrationTests().fixture(root)
        config['base_config']['epoch_logging']=logging_policy()
        config['cases']=[dict(name='long_60',epochs=3,early_stopping=False,patience=2)]
        save_json(root/'config.json',config);prepare_train_monitor(root)
        proof=json.loads((root/'source_provenance.json').read_text())
        proof['files'].update({str(p.relative_to(root)):digest(p) for p in (root/'train_monitor_bank').rglob('*') if p.is_file()})
        proof['files']['config.json']=digest(root/'config.json');save_json(root/'source_provenance.json',proof)
        return config,splits

    def test_single60_mode_cannot_silently_schedule_an_extra_training_or_test(self):
        request=dict(execution_mode='single_60',synthetic_generator='model_agnostic_v2',
                     epoch_logging=logging_policy(),cases=[dict(name='long_60',epochs=60,early_stopping=False,patience=6)])
        self.assertEqual(validate_cases(request),'single_60')
        for update in (dict(cases=[dict(name='long_60',epochs=59,early_stopping=False,patience=6)]),
                       dict(cases=[dict(name='early_stop',epochs=60,early_stopping=True,patience=6)]),
                       dict(synthetic_generator='legacy'),dict(epoch_logging={})):
            with self.assertRaises(ValueError):validate_cases({**request,**update})

    def test_monitor_is_fixed_producer_free_and_does_not_advance_training_rng(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);config,_=self.fixture(root);c=config['base_config']
            data=training_monitor_dataset(root)
            self.assertEqual(len(data),2);self.assertFalse(data.base.load_coarse)
            self.assertTrue(all(r['fold'] in (1,2,3) for r in data.rows))
            torch.manual_seed(4);model=TinyRefiner(image_channels=10);state=torch.get_rng_state().clone()
            first=evaluate_monitor(model,data,c,DenoisingLoss(0.))
            torch.testing.assert_close(state,torch.get_rng_state(),rtol=0,atol=0)
            second=evaluate_monitor(model,data,c,DenoisingLoss(0.))
            self.assertEqual(first,second);self.assertGreater(first['valid_pixels'],0)
            self.assertEqual(first['patches'],2);self.assertAlmostEqual(first['loss'],first['bce'])
            with self.assertRaises(ValueError):data.set_epoch(1)

    def test_epoch_curves_pair_identical_tags_and_use_epoch_not_batch_step(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);metrics=dict(loss=.4,bce=.4,texture=.1,iou=.7,dice=.8)
            with EpochCurves(root) as curves:
                curves.write(0,metrics,{**metrics,'loss':.5,'bce':.5})
                curves.write(1,{**metrics,'loss':.3,'bce':.3},{**metrics,'loss':.45,'bce':.45},dict(loss=.32,bce=.32,texture=.1))
                for side in ('train','validation'):
                    events=scalar_snapshot(root/side)
                    self.assertEqual([e.step for e in events['loss/total']],[0,1])
                    self.assertIn('metrics/denoising_iou',events)
            train=scalar_snapshot(root/'train');validation=scalar_snapshot(root/'validation')
            self.assertEqual(set(train),set(validation))
            self.assertAlmostEqual(train['loss/total'][-1].value,.3,places=6)
            self.assertAlmostEqual(validation['loss/total'][-1].value,.45,places=6)

    def test_preflight_requires_a_finite_gpu_monitoring_certificate(self):
        from scripts.run_segrefiner_agnostic import validate_preflight
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.fixture(root)
            proof=dict(valid=True,finite=True,original_buffers_unchanged=True,head_update_l1=.1,
                       extra_band_updates=[.1]*7,source_provenance_sha256=digest(root/'source_provenance.json'),
                       validation_bank_sha256=digest(root/'validation_bank/manifest.json'))
            with self.assertRaises(ValueError):validate_preflight(root,proof)
            proof.update(epoch_monitoring_finite=True,monitor_rng_unchanged=True,monitoring_patches=dict(train=1,validation=1))
            validate_preflight(root,proof)
            proof['monitor_rng_unchanged']=False
            with self.assertRaises(ValueError):validate_preflight(root,proof)

    def test_training_writes_epoch_curves_and_resumes_without_batch_events(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.fixture(root);real=a.train_epoch
            def interrupted(*args,**kwargs):
                if args[6]==2:raise RuntimeError('interrupted')
                return real(*args,**kwargs)
            with patch.object(a,'SegRefinerLR',TinyRefiner):
                with patch.object(a,'train_epoch',interrupted):
                    with self.assertRaisesRegex(RuntimeError,'interrupted'):a.train_case(root,'long_60')
                result=a.train_case(root,'long_60')
                direct=root/'direct';direct.mkdir();self.fixture(direct);a.train_case(direct,'long_60')
            tb=root/'tensorboard/long_60'
            self.assertFalse((tb/'train_batches').exists())
            for side in ('train','validation'):
                events=scalar_snapshot(tb/'curves'/side)
                self.assertEqual([e.step for e in events['loss/total']],[0,1,2,3])
            resumed=torch.load(root/'trials/long_60/last_checkpoint.pt',weights_only=False)
            straight=torch.load(direct/'trials/long_60/last_checkpoint.pt',weights_only=False)
            for name,value in resumed['model'].items():torch.testing.assert_close(value,straight['model'][name],rtol=0,atol=0)
            history=json.loads((root/'trials/long_60/history.json').read_text())
            self.assertEqual([r['epoch'] for r in history],[0,1,2,3])
            self.assertTrue(all('monitoring' in row for row in history))
            self.assertEqual(result['completed_epoch'],3)
            self.assertFalse((root/'trials/long_60/validation_epochs/epoch_01/masks').exists())


if __name__=='__main__':unittest.main()
