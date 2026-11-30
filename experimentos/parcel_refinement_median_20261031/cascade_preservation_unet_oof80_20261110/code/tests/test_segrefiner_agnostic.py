import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import test_segrefiner_synthetic_search as pilot_tests
from parcel_hrnet.engine import digest,save_json
from parcel_segrefiner.data import SegRefinerDataset
from parcel_segrefiner import synthetic_search as search


class AgnosticTests(unittest.TestCase):
    def fixture(self,root):
        pilot_tests.TrainingResumeTests().prepare(root,'adamw',10)
        settings=json.loads((root/'search_config.json').read_text());candidate=search.search_candidates(settings)[0]
        c=search.trial_config(settings,candidate)
        c.update(synthetic_repeats=4,min_delta=1.,amp_initial_scale=1024.)
        splits=json.loads((root/'split_manifest.json').read_text())
        splits=dict(train=splits['train'],val=splits['val_full'],test=[dict(patch_id=5,fold=5,dates=[20180101])])
        shutil.rmtree(Path(c['coarse_run'])/'coarse')
        cases=[dict(name='early_stop',epochs=4,early_stopping=True,patience=2),
               dict(name='long_60',epochs=4,early_stopping=False,patience=2)]
        config=dict(base_config=c,cases=cases,validation_seed=1729,validation_identity_probability=.1,
                    selection_metric='mean_iou_boundary_iou',test_hrnet_checkpoint_sha256='toy-hrnet')
        save_json(root/'config.json',config);save_json(root/'split_manifest.json',splits)
        from parcel_segrefiner.agnostic import prepare_validation_bank
        prepare_validation_bank(root)
        inputs={}
        for row in splits['train']+splits['val']:
            for kind in ('images','targets'):
                relative=f'inputs/{kind}/{row["patch_id"]}.npy';inputs[relative]=digest(Path(c['coarse_run'])/relative)
        save_json(root/'input_provenance.json',dict(files=inputs))
        bank={str(p.relative_to(root)):digest(p) for p in (root/'validation_bank').rglob('*') if p.is_file()}
        bank.update({'config.json':digest(root/'config.json'),'split_manifest.json':digest(root/'split_manifest.json')})
        save_json(root/'source_provenance.json',dict(files=bank,initial_checkpoint_sha256=digest(c['initial_checkpoint'])))
        return config,splits

    def test_validation_bank_is_fixed_fold4_and_never_reads_real_coarses(self):
        from parcel_segrefiner.agnostic import validation_dataset
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);c,splits=self.fixture(root)
            data=validation_dataset(root);a=data.native(0);b=data.native(0)
            torch.testing.assert_close(a['coarse_mask'],b['coarse_mask'],rtol=0,atol=0)
            self.assertEqual(a['metadata']['geographic_fold'],4)
            self.assertEqual(a['metadata']['coarse_source'],'synthetic')
            self.assertFalse(a['coarse_mask'][~a['valid_mask']].any())
            with self.assertRaises(ValueError):data.set_epoch(1)

    def test_early_stop_and_fixed_epochs_share_prefix_and_resume_exactly(self):
        from parcel_segrefiner import agnostic
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.fixture(root)
            real=agnostic.train_epoch
            def interrupted(*args,**kwargs):
                if args[6]==3:raise RuntimeError('interrupted epoch3')
                return real(*args,**kwargs)
            with patch.object(agnostic,'SegRefinerLR',pilot_tests.TinyRefiner):
                a=agnostic.train_case(root,'early_stop')
                with patch.object(agnostic,'train_epoch',interrupted):
                    with self.assertRaisesRegex(RuntimeError,'interrupted epoch3'):agnostic.train_case(root,'long_60')
                before=torch.load(root/'trials/early_stop/last_checkpoint.pt',weights_only=False)
                after=torch.load(root/'trials/long_60/last_checkpoint.pt',weights_only=False)
                self.assertEqual(before['epoch'],2);self.assertEqual(after['epoch'],2)
                for key,value in before['model'].items():torch.testing.assert_close(value,after['model'][key],rtol=0,atol=0)
                b=agnostic.train_case(root,'long_60')
                direct=root/'uninterrupted';direct.mkdir();self.fixture(direct)
                agnostic.train_case(direct,'long_60')
                resumed=torch.load(root/'trials/long_60/last_checkpoint.pt',weights_only=False)
                straight=torch.load(direct/'trials/long_60/last_checkpoint.pt',weights_only=False)
                for key,value in straight['model'].items():torch.testing.assert_close(value,resumed['model'][key],rtol=0,atol=0)
                self.assertEqual(straight['scheduler'],resumed['scheduler'])
                self.assertEqual(straight['scaler'],resumed['scaler'])
                self.assertEqual([h['score'] for h in straight['history']],[h['score'] for h in resumed['history']])
                torch.testing.assert_close(straight['rng']['torch'],resumed['rng']['torch'],rtol=0,atol=0)
                torch.testing.assert_close(straight['rng']['loader'],resumed['rng']['loader'],rtol=0,atol=0)
                for param,state in straight['optimizer']['state'].items():
                    for key,value in state.items():
                        if isinstance(value,torch.Tensor):torch.testing.assert_close(value,resumed['optimizer']['state'][param][key],rtol=0,atol=0)
                        else:self.assertEqual(value,resumed['optimizer']['state'][param][key])
            self.assertEqual(a['completed_epoch'],2);self.assertEqual(b['completed_epoch'],4)
            self.assertEqual(a['training_samples_per_epoch'],8)
            self.assertFalse((root/'test').exists())
            self.assertEqual(agnostic.train_case(root,'early_stop'),a)
            checkpoint=root/'trials/long_60/last_model.pth';checkpoint.write_bytes(b'changed')
            with self.assertRaises(ValueError):agnostic.verify_case(root,'long_60')

    def test_final_test_requires_both_finished_cases(self):
        from scripts.run_segrefiner_agnostic import final_comparison
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.fixture(root)
            with self.assertRaisesRegex(ValueError,'both|Both'):
                final_comparison(root)

    def test_final_comparison_exports_three_predeclared_endpoints_and_rejects_tampering(self):
        from parcel_segrefiner import agnostic
        from scripts.run_segrefiner_agnostic import final_comparison
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);config,_=self.fixture(root);c=config['base_config'];cache=Path(c['coarse_run'])
            with patch.object(agnostic,'SegRefinerLR',pilot_tests.TinyRefiner):
                agnostic.train_case(root,'early_stop');agnostic.train_case(root,'long_60')
            test_inputs={}
            for kind in ('images','targets'):
                relative=f'inputs/{kind}/5.npy';shutil.copyfile(cache/f'inputs/{kind}/3.npy',cache/relative);test_inputs[relative]=digest(cache/relative)
            save_json(root/'test_data_provenance.json',dict(files=test_inputs))
            target=np.load(cache/'inputs/targets/5.npy');classes=(target==1).astype(np.uint8)
            arrays=dict(classes=classes,masks=classes,probabilities=np.stack((1-classes,classes,np.zeros_like(classes))).astype(np.float32))
            hashes={}
            for kind,value in arrays.items():
                path=cache/f'coarse/official_out_of_fold/{kind}/5.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,value);hashes[kind]=digest(path)
            save_json(cache/'coarse/official_out_of_fold/metadata/5.json',dict(patch_id=5,geographic_fold=5,producer_fold=1,
                      folds=dict(train=[1,2,3],val=[4],test=[5]),checkpoint_sha256='toy-hrnet',artifacts_sha256=hashes))
            with patch.object(agnostic,'SegRefinerLR',pilot_tests.TinyRefiner):result=final_comparison(root)
            self.assertEqual(set(result['endpoints']),{'early_best','long_last','long_best'})
            self.assertEqual(result['patches'],1)
            self.assertEqual(final_comparison(root),result)
            metric=root/'test/early_best/metrics.json';d=json.loads(metric.read_text());d['refined']['iou']=.99;save_json(metric,d)
            with self.assertRaises(ValueError):final_comparison(root)

    def test_shared_generator_preserves_legacy_corruptions(self):
        from parcel_segrefiner.curriculum import SyntheticCoarseDataset,corrupt_mask
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);config,splits=self.fixture(root)
            c=config['base_config'];base=SegRefinerDataset(c['coarse_run'],splits['train'],image_channels=10,load_coarse=False)
            data=SyntheticCoarseDataset(base,4,42,.1);data.set_epoch(3)
            for index in range(len(data)):
                patch,replica=divmod(index,4);sample=base.native(patch);pid=sample['metadata']['patch_id']
                rng=np.random.default_rng(np.random.SeedSequence([42,3,pid,replica]))
                target=sample['target'].numpy();valid=sample['valid_mask'].numpy()
                old=target&valid if rng.random()<.1 else corrupt_mask(target,valid,rng)
                np.testing.assert_array_equal(data.native(index)['coarse_mask'].numpy(),old)


if __name__=='__main__':unittest.main()
